import { useEffect, useId, useState, type FormEvent } from "react";
import { ThinkingSelector, supportsMode, modeLabels } from "./thinking";
import { api, selectedBenchmarks, type Deployment, type ThinkingMode, type DatasetHub, type DatasetOption, type DatasetSelection, type IndependentRun, type PerformanceDataset, type SavedTestPlan, type TestKind, type TestPlanInput } from "./api";
import { BenchmarkPicker, BenchmarkSubsetSettings, selectionKey } from "./benchmark-picker";
import { datasetKey } from "./dataset-filters";
import { DeleteConfigurationDialog, RequiredHint, RequiredMark } from "./forms";
import { useLocale } from "./i18n";

export const kindLabels = { quality: ["模型评估", "Model evaluation"], performance: ["性能测试", "Performance testing"] } as const;
export const performanceDatasets = {
  openqa: ["OpenQA · 短问答", "OpenQA · Short questions"],
  longalpaca: ["LongAlpaca · 长指令", "LongAlpaca · Long instructions"],
  share_gpt_zh: ["ShareGPT 中文对话", "ShareGPT Chinese conversations"],
  share_gpt_en: ["ShareGPT 英文对话", "ShareGPT English conversations"],
  reference_corpus: ["固定语料", "Reference corpus"],
  real40_en: ["英文 Real40", "English Real40"],
  chinese32: ["中文业务单轮", "Chinese single-turn tasks"],
  random: ["随机 Token 输入", "Random token inputs"],
  line_by_line: ["自定义逐行文本", "Custom text, one prompt per line"],
  fixed: ["固定文本", "Fixed prompt"],
} satisfies Record<PerformanceDataset, [string, string]>;
const outputPresets = [4, 8, 16, 32, 64].map((thousands) => thousands * 1024);
const timeoutPresets = [1, 5, 10, 20, 30];
const secondsPerMinute = 60;

function text(data: FormData, key: string): string {
  return String(data.get(key) ?? "").trim();
}

function optionalNumber(data: FormData, key: string): number | null {
  const value = text(data, key);
  return value ? Number(value) : null;
}

function parseCounts(value: string, error: string, minimum = 1): number[] {
  const parts = value.split(/[,，]/).map((part) => part.trim());
  if (parts.some((part) => !/^\d+$/.test(part) || Number(part) < minimum)) throw new Error(error);
  return parts.map(Number);
}

function WorkloadHint({ dataset, hub }: { dataset: PerformanceDataset; hub: DatasetHub }) {
  const { t } = useLocale();
  const source = hub === "modelscope" ? "ModelScope" : "Hugging Face";
  switch (dataset) {
    case "fixed":
    case "line_by_line":
      return null;
    case "chinese32":
      return t("自动使用内置的 32 道中文单轮任务。", "Uses the 32 built-in Chinese single-turn prompts.");
    case "real40_en":
      return t("自动使用内置的 40 道英文任务。", "Uses the 40 built-in English prompts.");
    case "reference_corpus":
      return t("自动生成压测输入，默认用预热返回的 Token 数校准长度。", "Generates prompts and uses warm-up token counts to adjust their length by default.");
    case "random":
      return t("使用模型的 Tokenizer 自动生成随机输入。", "Generates random prompts using the model’s tokenizer.");
    default:
      return t(`自动读取题库，首次运行从 ${source} 下载。`, `Uses dataset prompts, downloaded from ${source} on first use.`);
  }
}

function QuickNumberField({ label, name, initial, min, max, step, presets, formatPreset, hint, optional = false }: {
  label: string; name: string; optional?: boolean; initial: number | ""; min: number; max: number; step?: "any"; presets: number[];
  formatPreset?: (preset: number) => string; hint: string;
}) {
  const { t, locale } = useLocale();
  const id = useId();
  const [value, setValue] = useState(String(initial));
  const hintId = id + "-hint";
  return <div className="field">
    <label htmlFor={id}>{label}{!optional && <RequiredMark />}</label>
    <input id={id} name={name} type="number" required={!optional} min={min} max={max} step={step} value={value}
      aria-describedby={hintId} onChange={(event) => setValue(event.target.value)} />
    <div className="actions number-presets" role="group" aria-label={t(`常用${label}`, `Common values for ${label.toLowerCase()}`)}>
      {presets.map((preset) => <button key={preset} type="button" className="secondary"
        aria-pressed={Number(value) === preset} onClick={() => setValue(String(preset))}>{formatPreset?.(preset) ?? preset.toLocaleString(locale)}</button>)}
    </div>
    <small id={hintId}>{hint}</small>
  </div>;
}

export function TestForm({ kind, deployment, deploymentId, modelEditing, datasets, datasetHub, running, initialDataset, initialSettings, onStarted }: {
  kind: TestKind;
  deploymentId?: string;
  deployment?: Deployment;
  modelEditing: boolean;
  datasets: DatasetOption[];
  datasetHub: DatasetHub;
  running: boolean;
  initialDataset?: string;
  initialSettings?: TestPlanInput;
  onStarted: (run: IndependentRun) => void;
}) {
  const { t, locale } = useLocale();
  const [plans, setPlans] = useState<SavedTestPlan[]>([]);
  const [loading, setLoading] = useState(true);
  const [listError, setListError] = useState(false);
  const [probeError, setProbeError] = useState("");
  async function checkSwitch() {
    if (!deploymentId || running || pending || modelRequired) return;
    setProbeError(""); setPending("run");
    try { onStarted(await api.verifyThinking(deploymentId)); }
    catch (error) { setProbeError(error instanceof Error ? error.message : String(error)); }
    finally { setPending(undefined); }
  }
  const [selectedPlanId, setSelectedPlanId] = useState("");
  const [appliedPlan, setAppliedPlan] = useState<{ settings?: TestPlanInput; revision: number }>();
  const [notice, setNotice] = useState<"saved" | "deleted">();
  const [deleteTarget, setDeleteTarget] = useState<SavedTestPlan>();
  const [pending, setPending] = useState<PlanAction>();
  const selectedPlan = loading ? undefined : plans.find((plan) => plan.id === selectedPlanId);
  const blankPlan = appliedPlan !== undefined && !appliedPlan.settings;
  const builtInPlans = plans.filter((plan) => plan.built_in);
  const personalPlans = plans.filter((plan) => !plan.built_in);
  const planDate = new Intl.DateTimeFormat(locale, { dateStyle: "short", timeStyle: "medium" });
  const [usingBuiltIn, setUsingBuiltIn] = useState(false);
  const modelRequired = modelEditing ? t("保存或取消模型编辑后即可启动。", "Save or cancel the model edits before starting.")
    : !deploymentId ? t("选择或保存本次测试的模型后即可启动。", "Select or save the model under test before starting.") : undefined;

  useEffect(() => {
    let current = true;
    setLoading(true);
    setListError(false);
    api.testPlans(kind, datasetHub).then((stored) => {
      if (!current) return;
      const storedIds = new Set(stored.map((plan) => plan.id));
      setPlans((local) => [...local.filter((plan) => !plan.built_in && !storedIds.has(plan.id)), ...stored]);
    }).catch(() => {
      if (current) setListError(true);
    }).finally(() => {
      if (current) setLoading(false);
    });
    return () => { current = false; };
  }, [kind, datasetHub]);

  function applyPlan(plan?: SavedTestPlan) {
    const settings = plan?.built_in
      ? { ...plan.settings, name: t(plan.settings.name, plan.name_en ?? plan.settings.name) }
      : plan?.settings;
    setSelectedPlanId(plan?.id ?? "");
    setAppliedPlan((current) => ({ settings, revision: (current?.revision ?? 0) + 1 }));
    setUsingBuiltIn(!!plan?.built_in);
    setNotice(undefined);
  }

  async function submitPlan(settings: TestPlanInput, action: PlanAction) {
    setPending(action);
    setNotice(undefined);
    try {
      if (action === "save") {
        const saved = await api.saveTestPlan(settings);
        setPlans((current) => [saved, ...current.filter((plan) => plan.id !== saved.id)]);
        setSelectedPlanId(saved.id);
        setUsingBuiltIn(false);
        setNotice("saved");
      } else if (deploymentId && !modelRequired) {
        onStarted(await api.startTest({ ...settings, deployment_id: deploymentId }));
      }
    } finally {
      setPending(undefined);
    }
  }

  const notices = {
    saved: t("测试方案已保存。", "Test plan saved."),
    deleted: t("已删除保存的方案。", "Saved plan deleted."),
  };

  return <section className="panel test-form">
    <h2>{t("测试方案", "Test plan")}</h2>
    <div className="saved-plans">
      <div className="actions saved-plan-picker">
        <label className="field"><span>{t("方案选择", "Choose a plan")}</span>
          <select value={selectedPlan?.id ?? "draft"} disabled={loading || !!pending}
            onChange={(event) => applyPlan(plans.find((plan) => plan.id === event.target.value))}>
            {/* Keep the clear action selectable even while editing a custom draft. */}
            <option hidden disabled value="draft">{loading ? t("正在读取方案…", "Loading plans…")
              : blankPlan ? t("自定义方案 · 编辑中", "Custom plan · editing") : t("选择方案", "Select a plan")}</option>
            <option value="">{t("自定义方案", "Custom plan")}</option>
            {!!builtInPlans.length && <optgroup label={t("内置方案", "Built-in plans")}>
              {builtInPlans.map((plan) => <option key={plan.id} value={plan.id}>
                {t(plan.settings.name, plan.name_en ?? plan.settings.name)}
              </option>)}
            </optgroup>}
            {!!personalPlans.length && <optgroup label={t("我的方案", "My plans")}>
              {personalPlans.map((plan) => <option key={plan.id} value={plan.id}>
                {plan.settings.name} · {planDate.format(new Date(plan.created_at))}
              </option>)}
            </optgroup>}
          </select>
        </label>
        {selectedPlan && <button type="button" className="secondary" disabled={!!pending}
          onClick={() => applyPlan(selectedPlan)}>{t("恢复方案参数", "Reset to plan defaults")}</button>}
        {selectedPlan && !selectedPlan.built_in && <button type="button" className="secondary danger-button" disabled={!!pending}
          onClick={() => setDeleteTarget(selectedPlan)}>{t("删除方案", "Delete plan")}</button>}
      </div>
      {selectedPlan?.built_in && <p className="quiet">{t(selectedPlan.description_zh ?? "", selectedPlan.description_en ?? "")}</p>}
      {kind === "quality" && datasetHub === "huggingface" && !loading && !listError && !builtInPlans.length && <p className="quiet">
        {t("量化组合方案使用 ModelScope。可在题库设置切换数据源，也可继续手动选择题库。",
          "The quantization plans use ModelScope. Switch sources in Benchmark settings or select benchmarks manually.")}
      </p>}
      {listError && <p className="error" role="alert">{t("暂时无法读取方案，刷新页面后可重试。", "Could not load plans. Refresh the page to try again.")}</p>}
      {notice && <p className="quiet" role="status">{notices[notice]}</p>}
    </div>
    {deleteTarget && <DeleteConfigurationDialog name={deleteTarget.settings.name}
      title={t("删除测试方案？", "Delete test plan?")}
      description={t("该方案将从已保存列表中移除。当前表单中的参数和历史测试记录会保留。",
        "The plan will be removed from the saved list. Current form values and test records will be kept.")}
      onCancel={() => setDeleteTarget(undefined)} onConfirm={async () => {
        await api.deleteTestPlan(deleteTarget.id);
        setPlans((current) => current.filter((plan) => plan.id !== deleteTarget.id));
        setSelectedPlanId("");
        setNotice("deleted");
        setDeleteTarget(undefined);
      }} />}
    {kind === "performance" && ["template","top_level"].includes(deployment?.thinking_control ?? "") &&
      <details className="connection-options">
        <summary>{t("验证思考开关", "Check thinking control")}</summary>
        <p className="quiet">{t("跟随服务、开启、关闭各发两道短题。单并发，温度 0，最多输出 1024 Token，单次超时 90 秒。结果单独保存，不计入性能对比。",
          "Two short prompts per mode (default, on, off), one at a time, temperature 0, 1024 output tokens, 90 seconds per request. Stored separately from performance comparisons.")}</p>
        <button type="button" className="secondary" disabled={running || !!pending || !!modelRequired}
          onClick={checkSwitch}>{t("启动验证（6 次请求）","Start check (6 requests)")}</button>
        {probeError && <p className="error" role="alert">{probeError}</p>}
      </details>}
    <RequiredHint />
    <TestParameters deployment={deployment} key={appliedPlan?.revision} kind={kind} datasets={datasets} datasetHub={datasetHub} running={running} pending={pending}
      initialDataset={appliedPlan ? undefined : initialDataset} initialSettings={appliedPlan ? appliedPlan.settings : initialSettings} modelRequired={modelRequired}
      blankPlan={blankPlan} usingBuiltIn={usingBuiltIn} onSubmitPlan={submitPlan} />
  </section>;
}

type PlanAction = "run" | "save";

function TestParameters({ kind, deployment, datasets, datasetHub, running, pending, initialDataset, initialSettings, modelRequired, blankPlan, usingBuiltIn, onSubmitPlan }: {
  kind: TestKind;
  datasets: DatasetOption[];
  datasetHub: DatasetHub;
  running: boolean;
  pending?: PlanAction;
  initialDataset?: string;
  initialSettings?: TestPlanInput;
  modelRequired?: string;
  deployment?: Deployment;
  blankPlan: boolean;
  usingBuiltIn: boolean;
  onSubmitPlan: (settings: TestPlanInput, action: PlanAction) => Promise<void>;
}) {
  const { t } = useLocale();
  const [error, setError] = useState("");
  const quality = initialSettings?.kind === "quality" ? initialSettings : undefined;
  const performance = initialSettings?.kind === "performance" ? initialSettings : undefined;
  const [scopeChoice, setScopeChoice] = useState(quality?.limit_scope ?? (blankPlan ? "" : "subset"));
  const limitScope = scopeChoice === "total" ? "total" : "subset";
  const initialWorkload = performance ? performance.dataset ?? "fixed" : blankPlan ? "" : "openqa";
  const [workloadDataset, setWorkloadDataset] = useState<PerformanceDataset | "">(initialWorkload);
  const [workloadText, setWorkloadText] = useState(performance?.prompt ?? "");
  const [tokenizerPaths, setTokenizerPaths] = useState<Partial<Record<PerformanceDataset, string>>>(() =>
    initialWorkload ? { [initialWorkload]: performance?.tokenizer_path ?? "" } : {});
  const tokenizerPath = workloadDataset ? tokenizerPaths[workloadDataset] ?? "" : "";
  function setTokenizerPath(value: string) {
    if (workloadDataset) setTokenizerPaths(previous => ({ ...previous, [workloadDataset]: value }));
  }
  const textWorkload = workloadDataset === "fixed" || workloadDataset === "line_by_line";
  const usesRandomTokens = workloadDataset === "random";
  const referenceCorpus = workloadDataset === "reference_corpus";
  const missingTokenizer = usesRandomTokens && !tokenizerPath.trim();
  const originalWorkload = workloadDataset === initialWorkload;
  const [mode, setMode] = useState<ThinkingMode>(initialSettings?.thinking_mode ?? "default");
  const [preview, setPreview] = useState<FormData>();
  const unsupportedMode = !!deployment && !supportsMode(deployment, mode);
  const direct = mode === "off" || deployment?.thinking_control === "always_off";
  const initialDeadlineSeconds = initialSettings?.request_deadline_s ?? 60;
  const initialDeadlineMinutes = Number((initialDeadlineSeconds / secondsPerMinute).toFixed(6));
  const choices = datasets.filter((row) => row.runnable !== false);
  const [selections, setSelected] = useState<DatasetSelection[]>(() => {
    if (quality) return selectedBenchmarks(quality);
    if (!initialDataset) return [];
    const [dataset_id, dataset_revision] = JSON.parse(initialDataset) as [string, string];
    return [{ dataset_id, dataset_revision }];
  });
  const availableKeys = new Set(choices.map(datasetKey));
  const selectedKeys = new Set(selections.map(selectionKey));
  const alternateVersions = new Map(choices.flatMap((row) => row.alternate_revision
    ? [[datasetKey({ id: row.id, revision: row.alternate_revision }), row.revision] as const] : []));
  const selected = selections.map((item) => {
    const revision = alternateVersions.get(selectionKey(item));
    if (!revision) return item;
    const replacement = { ...item, dataset_revision: revision };
    return selectedKeys.has(selectionKey(replacement)) ? item : replacement;
  });
  const invalidDataset = kind === "quality"
    ? !selected.length || selected.some((item) => !availableKeys.has(selectionKey(item)))
    : !workloadDataset;
  const showSavedAdvanced = !!quality && (quality.sample_limit != null || quality.sample_seed != null
    || quality.temperature != null || quality.top_p != null || quality.seed != null || quality.frequency_penalty != null
    || quality.presence_penalty != null || !!quality.system_prompt || selectedBenchmarks(quality).some((item) => !!item.subsets?.length));

  function summarize(data: FormData) {
    const deadline = optionalNumber(data, "deadline_minutes");
    const output = optionalNumber(data, "tokens");
    const room = deployment?.context_window && output ? deployment.context_window - output : null;
    let count: number | null = null, warmups = 0, waves = 0;
    if (kind === "quality" && selected.length) {
      const limit = optionalNumber(data, "limit");
      const sizes = selected.map(item => item.sample_limit ??
        choices.find(d => datasetKey(d) === selectionKey(item))?.case_count);
      const repeats = optionalNumber(data,"repeats"), batch = optionalNumber(data,"eval_batch_size");
      if (repeats && batch && (!limit || limitScope === "total")) {
        const total = sizes.every(v => v != null) ? sizes.reduce<number>((n,v) => n + (v ?? 0),0) : null;
        const bound = total && limit ? Math.min(total,limit) : total ?? limit;
        if (bound) { count = bound * repeats; waves = Math.ceil(count / batch); }
      }
    } else if (kind === "performance") {
      try {
        const levels = parseCounts(text(data,"concurrency"),"");
        const requests = parseCounts(text(data,"requests"),"");
        const warm = parseCounts(text(data,"warmup"),"",0);
        if ([requests,warm].every(v => v.length === 1 || v.length === levels.length)) {
          count = levels.reduce((n,_,i) => n + (requests[i] ?? requests[0]),0);
          warmups = levels.reduce((n,_,i) => n + (warm[i] ?? warm[0]),0);
          waves = levels.reduce((n,c,i) => n + Math.ceil((requests[i] ?? requests[0])/c),warmups);
        }
      } catch { /* The incomplete form remains editable. */ }
    }
    const lines = [
      t("预计正式请求","Estimated measured requests") + " " + (count ?? t("待样本确定","pending selection")) +
        (kind === "performance" ? " · " + t("额外预热","Extra warm-ups") + " " + warmups : ""),
      t(...modeLabels[mode]) + " · " + t("最大输出","Output limit") + " " + (output ?? t("服务默认","server default")) +
        " · " + t("剩余输入空间（含模板）","Available input including template") + " " + (room ?? t("未知","unknown")),
      t("单请求超时（分钟）","Timeout (min)") + " " + (deadline ?? "—") +
        (waves && deadline ? " · " + t("按每轮均超时估算（分钟）","All waves at timeout (min)") + " " + Math.ceil(deadline*waves) : ""),
      t("实际题量以加载后为准。用时估算不含下载、评分和限速等待。","Actual count depends on loaded samples. Estimates exclude downloads, scoring and pacing."),
    ];
    if (kind === "performance" && deadline && waves * deadline > Math.max(30,6*deadline))
      lines.push(t("若响应接近单次超时，可能超过任务时限，建议拆档。","Slow responses could exceed the task deadline. Consider splitting levels."));
    return lines;
  }

  async function submit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    const submitter = (event.nativeEvent as SubmitEvent).submitter;
    const action = submitter?.getAttribute("value") === "save" ? "save" : "run";
    if (pending || invalidDataset || (action === "run" && (running || modelRequired || missingTokenizer))) return;
    setError("");
    const data = new FormData(event.currentTarget);
    const deadlineMinutes = Number(text(data, "deadline_minutes"));
    const common = {
      name: text(data, "name"),
      thinking_mode: mode,
      thinking_budget: direct ? null : optionalNumber(data, "thinking_budget"),
      reasoning_effort: direct ? null : text(data, "reasoning_effort") || null,
      request_deadline_s: deadlineMinutes === initialDeadlineMinutes
        ? initialDeadlineSeconds : Number((deadlineMinutes * secondsPerMinute).toPrecision(15)),
    };
    try {
      if (action === "run" && unsupportedMode) throw new Error(t("请先配置思考控制方式。", "Configure thinking control first."));
      const budget = optionalNumber(data, "tokens");
      if (common.thinking_budget && budget && common.thinking_budget >= budget)
        throw new Error(t("思考预算须小于最大输出，请给正文预留空间。","Reserve output tokens for the visible answer."));
      if (action === "run" && budget && deployment) {
        const reserve = referenceCorpus ? optionalNumber(data, "max_prompt_length") || 1 : 1;
        if ((deployment.output_limit && budget > deployment.output_limit) ||
            (deployment.context_window && budget + reserve > deployment.context_window))
          throw new Error(t("超过模型的输出或上下文上限，请调整 Token 数。", "Reduce the token budget to fit the configured limits."));
      }
      let input: TestPlanInput;
      if (kind === "quality") {
        const limit = optionalNumber(data, "limit");
        if (limit != null && limit >= 1 && !Number.isInteger(limit))
          throw new Error(t("题数请填整数，比例请填 0 到 1 之间的小数。", "Use a whole count or a fraction between 0 and 1."));
        input = {
          ...common, kind, datasets: selected, max_output_tokens: optionalNumber(data, "tokens"),
          limit_scope: limitScope, eval_batch_size: Number(text(data, "eval_batch_size")),
          repeats: Number(text(data, "repeats")), stream: data.has("stream"),
          top_k: optionalNumber(data, "top_k"), strict_scoring: data.has("strict_scoring"), sample_limit: limit,
          sample_seed: optionalNumber(data, "sample_seed"), system_prompt: text(data, "system") || null,
          temperature: optionalNumber(data, "temperature"), top_p: optionalNumber(data, "top_p"),
          seed: optionalNumber(data, "seed"), frequency_penalty: optionalNumber(data, "frequency_penalty"),
          presence_penalty: optionalNumber(data, "presence_penalty"),
        };
      } else {
        if (!workloadDataset) return;
        const rate = optionalNumber(data, "request_rate");
        if (rate != null && rate !== -1 && rate < 0.01)
          throw new Error(t("速率请填至少 0.01，留空或填 -1 表示不限速。", "Enter at least 0.01, or leave blank or set -1 for no limit."));
        const levels = parseCounts(text(data, "concurrency"), t("并发档位须用逗号分隔，例如 1, 2, 4。",
          "Separate concurrency levels with commas, for example 1, 2, 4."));
        const counts = parseCounts(text(data, "requests"), t("填写一个请求数，或为每档填写一个请求数并用逗号分隔。",
          "Enter one request count, or one count per level separated by commas."));
        if (counts.length !== 1 && counts.length !== levels.length) throw new Error(t("多个请求数必须与并发档位一一对应。",
          "Multiple request counts must match the concurrency levels one to one."));
        const warmups = parseCounts(text(data, "warmup"), t("填写一个预热数，或为每档填写一个预热数并用逗号分隔。",
          "Enter a warm-up count, or one count per level separated by commas."), 0);
        if ((warmups.length !== 1 && warmups.length !== levels.length) || warmups.some((count) => count > 16))
          throw new Error(t("每档预热须为 0–16，多个数值须与并发档位一一对应。",
            "Use 0–16 warm-ups per level. Multiple counts must match the concurrency levels one to one."));
        const minLength = optionalNumber(data, "min_prompt_length");
        const maxLength = optionalNumber(data, "max_prompt_length");
        const usesTokenizer = usesRandomTokens || referenceCorpus || !!minLength || !!maxLength;
        input = {
          ...common, kind, max_output_tokens: Number(text(data, "tokens")),
          rate_mode: text(data, "rate_mode") === "fixed" ? "fixed" : "poisson",
          dataset: workloadDataset, dataset_hub: datasetHub, prompt: textWorkload ? workloadText : null,
          concurrency: levels, requests_per_level: counts.length === 1 ? counts[0] : counts,
          warmup_requests: warmups.length === 1 ? warmups[0] : warmups,
          request_rate: rate === -1 ? null : rate,
          min_output_tokens: optionalNumber(data, "min_tokens"), min_prompt_length: minLength,
          max_prompt_length: maxLength, tokenizer_path: usesTokenizer ? tokenizerPath.trim() || null : null,
          seed: optionalNumber(data, "workload_seed") ?? 42,
          temperature: optionalNumber(data, "temperature"), top_p: optionalNumber(data, "top_p"),
        };
      }
      await onSubmitPlan(input, action);
    } catch (failure) {
      setError(failure instanceof Error ? failure.message : action === "save" ? t("保存失败", "Could not save the plan")
        : t("启动失败", "Could not start the test"));
    }
  }

  return (
    <form onSubmit={submit} onChange={e => { if (preview) setPreview(new FormData(e.currentTarget)); }}>
      <div className="form-grid">
        <label className={kind === "quality" || referenceCorpus ? "field field-wide" : "field"}><span>{t("任务名称", "Task name")}<RequiredMark /></span>
          <input required name="name" maxLength={160} defaultValue={initialSettings?.name} placeholder={kind === "quality"
            ? t("例如 中文推理回归", "e.g. Reasoning regression") : t("例如 API 并发容量", "e.g. API concurrency capacity")} />
          <small>{t("保存方案时使用此名称。", "Used as the name when saving the plan.")}</small>
        </label>
        {kind === "quality" ? <>
          <BenchmarkPicker choices={choices} selected={selected} onChange={setSelected} />
          {selected.some(item => item.dataset_id === "evalscope-humaneval") &&
            <small className="field-wide">{t("HumanEval 在隔离环境中运行 Python 测试，每题限时 4 秒。每题生成一次时，通过率即 pass@1。",
              "HumanEval runs Python tests in isolation with a 4-second limit per problem. With one generation per problem, the pass rate is pass@1.")}</small>}
        </> : <>
          <label className="field"><span>{t("测试数据集", "Workload dataset")}<RequiredMark /></span>
            <select name="workload_dataset" required value={workloadDataset} onChange={(event) => {
              setWorkloadDataset(event.target.value as PerformanceDataset);
              setError("");
            }}>
              <option value="" disabled hidden>{t("请选择测试数据集", "Select a workload dataset")}</option>
              {Object.entries(performanceDatasets).map(([id, labels]) => <option value={id} key={id}>{t(...labels)}</option>)}
            </select>
            {workloadDataset && !textWorkload && <small role="status"><WorkloadHint dataset={workloadDataset} hub={datasetHub} /></small>}
          </label>
          {textWorkload && <label className="field field-wide"><span>{t("压测输入", "Load test prompt")}<RequiredMark /></span>
            <textarea name="prompt" rows={4} required maxLength={65536} value={workloadText} onChange={(event) => setWorkloadText(event.target.value)}
              placeholder={workloadDataset === "line_by_line" ? t("每行输入一条请求", "Enter one prompt per line")
                : t("每个并发档发送相同的输入文本", "Use the same input text at each concurrency level")} />
          </label>}
          {usesRandomTokens && <label className="field field-wide">
            <span>Tokenizer {t("路径", "directory")}<RequiredMark /></span>
            <input name="tokenizer_path" maxLength={1024} required
              value={tokenizerPath} onChange={(event) => setTokenizerPath(event.target.value)}
              placeholder={t("填写服务端上的模型分词器目录", "Model tokenizer directory on the server")} />
            <small>{t("启动前请填写运行 ModelCaliper 的电脑上与模型匹配的分词器目录。",
              "To start, enter the matching tokenizer directory on the computer running ModelCaliper.")}</small>
          </label>}
          {referenceCorpus && <label className="field"><span>{t("目标输入 Token", "Target input tokens")}<RequiredMark /></span>
            <input name="max_prompt_length" type="number" required min={128} max={131072}
              defaultValue={originalWorkload ? performance?.max_prompt_length ?? 512 : 512} />
            <small>{tokenizerPath.trim() ? t("按本地分词器计算，包含聊天模板。", "Counted with the local tokenizer, including the chat template.")
              : t("缺少预热用量时按字符估算。实际 Token 数以接口返回为准。",
                "Falls back to character count without warm-up usage. Actual token counts come from the model API.")}</small>
          </label>}
          <div className="form-grid field-wide request-counts">
            <label className="field"><span>{t("并发档位", "Concurrency levels")}<RequiredMark /></span>
              <input name="concurrency" required defaultValue={performance?.concurrency.join(", ") ?? (blankPlan ? "" : "1")} />
              <small>{t("每档最多同时在途的请求数，多个档位用逗号分隔。", "Maximum in-flight requests. Separate levels with commas.")}</small>
            </label>
            <label className="field"><span>{t("每档正式请求数", "Measured requests per level")}<RequiredMark /></span>
              <input name="requests" required defaultValue={Array.isArray(performance?.requests_per_level)
                ? performance.requests_per_level.join(", ") : performance?.requests_per_level ?? (blankPlan ? "" : 10)} />
              <small>{t("可填一个数用于所有档位，也可用逗号逐档填写。", "Use one count for all levels or separate counts with commas.")}</small>
            </label>
            <label className="field"><span>{t("每档预热请求", "Warm-up requests per level")}<RequiredMark /></span>
              <input name="warmup" required defaultValue={blankPlan ? "" : [performance?.warmup_requests ?? 0].flat().join(", ")} />
              <small>{t("每档填 0–16，多个档位用逗号分隔。填 0 跳过预热，预热不计入正式统计。", "Use 0–16 per level, separated by commas. Enter 0 to skip. Warm-ups are excluded from results.")}</small>
            </label>
          </div>
        </>}
        {kind === "quality" && <>
          <div className="form-grid field-wide request-counts">
            <label className="field"><span>{limitScope === "subset" ? t("每个子集样本上限", "Samples per subset") : t("样本数上限（合计）", "Sample limit (total)")}</span>
              <input name="limit" type="number" min={limitScope === "subset" ? 0.000001 : 1}
                step={limitScope === "subset" ? "any" : 1} max={20000} defaultValue={quality || blankPlan ? quality?.sample_limit ?? "" : 5}
                placeholder={t("留空跑全部可用样本", "Blank for all available samples")} />
              <small>{limitScope === "subset" ? t("填 5 表示每个子集最多 5 题，0.1 表示各取 10% 并向下取整。留空不限。", "5 limits each subset to 5. 0.1 takes 10% per subset, rounded down. Blank for all.")
                : t("所有题库共用上限，后面的题库可能未被抽中。", "A shared cap may skip later benchmarks.")}</small>
            </label>
            <label className="field"><span>{t("评估并发数", "Evaluation batch size")}<RequiredMark /></span>
              <input name="eval_batch_size" type="number" required min={1} max={64} defaultValue={quality?.eval_batch_size ?? (blankPlan ? "" : 8)} />
              <small>{t("同时等待模型回答的最大请求数。", "Maximum simultaneous model requests.")}</small>
            </label>
            <label className="field"><span>{t("每题重复次数", "Repeats per sample")}<RequiredMark /></span>
              <input name="repeats" type="number" required min={1} max={32} defaultValue={quality?.repeats ?? (blankPlan ? "" : 1)} />
              <small>{t("先选题再重复，每次独立请求并评分。", "Each selected question is sent and scored once per repeat.")}</small>
            </label>
          </div>
        </>}
        <QuickNumberField label={t("最大输出 Token", "Max output tokens")} name="tokens" min={1} max={131072}
          optional={kind === "quality"} initial={initialSettings?.max_output_tokens ?? (kind === "quality" || blankPlan ? "" : 512)} presets={outputPresets}
          formatPreset={(tokens) => `${tokens / 1024}K`}
          hint={kind === "quality" ? t("留空由模型服务决定输出上限。", "Leave blank to use the server limit.")
            : t("这是输出上限，模型可以提前结束。", "This is a cap. The model may stop earlier.")} />
        <QuickNumberField label={t("单请求超时（分钟）", "Request timeout (minutes)")} name="deadline_minutes"
          min={0.1 / secondsPerMinute} max={30} step="any" initial={blankPlan ? "" : initialDeadlineMinutes} presets={timeoutPresets}
          hint={t("每个请求的最长等待时间，可填写小数。", "Maximum wait time per request. Decimals are accepted.")} />
        <ThinkingSelector deployment={deployment} mode={mode} onChange={setMode} blank={blankPlan} />
        <label className="field"><span>{t("推理强度", "Reasoning effort")}</span>
          <input disabled={direct} name="reasoning_effort" maxLength={160} defaultValue={initialSettings?.reasoning_effort ?? ""} placeholder="low / medium / high" />
          <small>{t("按接口支持的取值填写，不确定时留空。", "Only set this if your endpoint supports it.")}</small>
        </label>
        {((deployment?.thinking_budget_parameter ?? "none") !== "none" || !!initialSettings?.thinking_budget) &&
          <label className="field"><span>{t("独立思考预算 Token", "Reasoning budget (tokens)")}</span>
            <input disabled={direct} type="number" min={1} max={131072} name="thinking_budget" defaultValue={initialSettings?.thinking_budget ?? ""} />
            <small>{deployment?.thinking_budget_parameter && deployment.thinking_budget_parameter !== "none"
              ? deployment.thinking_budget_parameter : t("当前模型未配置预算字段，请清空或修改模型配置。","Clear this field or configure a budget parameter.")}</small>
          </label>}
        {mode !== "default" && <small className="field-wide quiet">{t("输出预算可能包含思考。请预留提示词与模板空间。", "Output may include reasoning. Allow room for the prompt and template.")}
          {" · "}{t("上下文", "Context")} {deployment?.context_window ?? t("未知", "unknown")} · {t("服务输出上限", "Output limit")} {deployment?.output_limit ?? t("未知", "unknown")}</small>}
        {kind === "performance" && <details className="connection-options field-wide" open={blankPlan}
          onInvalidCapture={(event) => { event.currentTarget.open = true; }}>
          <summary>{t("高级压测参数", "Advanced load settings")}</summary>
          <div className="form-grid advanced-generation">
            <label className="field"><span>{t("速率限制（请求/秒）", "Request rate limit (requests/s)")}</span>
              <input name="request_rate" type="number" step="any" min={-1} max={10000} defaultValue={performance?.request_rate ?? ""}
                placeholder={t("留空或填 -1 不限速", "Blank or -1 for no rate limit")} />
            </label>
            <label className="field"><span>{t("限速方式", "Pacing")}</span>
              <select name="rate_mode" defaultValue={performance?.rate_mode ?? (blankPlan ? "" : "poisson")}>
                {blankPlan && <option value="">{t("默认（泊松到达）", "Default (Poisson)")}</option>}
                <option value="poisson">{t("泊松到达（平均速率）", "Poisson arrivals (mean rate)")}</option>
                <option value="fixed">{t("固定间隔", "Fixed interval")}</option>
              </select>
              <small>{t("只在填写速率时生效，仍受并发上限约束。", "Applies only with a rate. Concurrency still limits in-flight requests.")}</small>
            </label>
            {!referenceCorpus && <div className="form-grid field-wide" key={workloadDataset}>
              <label className="field"><span>{t("最小输入长度", "Minimum input length")}</span>
                <input name="min_prompt_length" type="number" min={0} max={131072}
                  defaultValue={originalWorkload ? performance?.min_prompt_length ?? "" : ""}
                  placeholder={usesRandomTokens ? "128" : t("留空不设下限", "Leave blank for no minimum")} />
              </label>
              <label className="field"><span>{t("最大输入长度", "Maximum input length")}</span>
                <input name="max_prompt_length" type="number" min={1} max={131072}
                  defaultValue={originalWorkload ? performance?.max_prompt_length ?? "" : ""}
                  placeholder={usesRandomTokens ? "512" : t("留空不设上限", "Leave blank for no maximum")} />
              </label>
            </div>}
            <label className="field"><span>{t("最小输出 Token", "Minimum output tokens")}</span>
              <input name="min_tokens" type="number" min={1} max={131072} defaultValue={performance?.min_output_tokens ?? ""} />
              <small>{t("仅在模型接口支持 min_tokens 时填写。", "Use this only if the model API supports min_tokens.")}</small>
            </label>
            {!usesRandomTokens && <label className="field"><span>Tokenizer {t("路径（选填）", "directory (optional)")}</span>
              <input name="tokenizer_path" maxLength={1024} value={tokenizerPath} onChange={(event) => setTokenizerPath(event.target.value)} />
              <small>{referenceCorpus
                ? t("留空自动估算。指定服务端的分词器目录可按模型聊天模板计算输入长度。",
                  "Leave blank for automatic sizing or enter a server-side tokenizer directory to use the model’s chat template.")
                : t("设置输入长度筛选时才使用并保存此路径。留空按字符计。",
                  "Used and saved only with input length filters. Leave blank to count characters.")}</small>
            </label>}
            <label className="field"><span>{t("温度", "Temperature")}</span>
              <input name="temperature" type="number" min={0} max={2} step="any" defaultValue={performance?.temperature ?? ""} />
            </label>
            <label className="field"><span>Top P</span>
              <input name="top_p" type="number" min={0.000001} max={1} step="any" defaultValue={performance?.top_p ?? ""} />
            </label>
            <label className="field"><span>{t("随机种子", "Random seed")}</span>
              <input name="workload_seed" type="number" min={0} max={2147483647} defaultValue={performance?.seed ?? (blankPlan ? "" : 42)} />
              <small>{t("控制随机输入和泊松到达时间，不传给模型。", "Controls random inputs and Poisson timing, not model generation.")}</small>
            </label>
          </div>
        </details>}
        {kind === "quality" && <details className="connection-options field-wide" open={blankPlan || showSavedAdvanced}
          onInvalidCapture={(event) => { event.currentTarget.open = true; }}>
          <summary>{t("高级推理参数", "Advanced generation settings")}</summary>
          <div className="form-grid advanced-generation">
            <BenchmarkSubsetSettings choices={choices} selected={selected} onChange={setSelected} />
            <label className="field"><span>{t("样本上限适用范围", "Limit scope")}</span>
              <select value={scopeChoice} onChange={e => setScopeChoice(e.target.value)}>
                {blankPlan && <option value="">{t("默认（每个子集）", "Default (per subset)")}</option>}
                <option value="subset">{t("每个子集分别计算", "Per subset")}</option>
                <option value="total">{t("全部题库合计", "Combined total")}</option>
              </select>
              <small>{t("单个题库另设的上限也会生效。", "Individual benchmark caps still apply.")}</small>
            </label>
            <label className="check"><input type="checkbox" name="stream" defaultChecked={quality?.stream ?? false} />
              {t("流式接收回答（可测首输出时间）", "Stream responses to measure time to first output")}</label>
            <label className="check"><input type="checkbox" name="strict_scoring" defaultChecked={quality?.strict_scoring ?? false} />
              {t("严格评分（单题评分异常即停止）", "Strict scoring (stop on a scoring error)")}</label>
            <label className="field"><span>Top K</span>
              <input type="number" name="top_k" min={1} defaultValue={quality?.top_k ?? ""} />
              <small>{t("每步仅从概率最高的 K 个候选中采样。", "Sample from the K most likely candidates.")}</small>
            </label>
            <label className="field"><span>{t("抽样种子", "Sampling seed")}</span>
              <input name="sample_seed" type="number" min={0} max={2147483647} defaultValue={quality?.sample_seed ?? ""}
                placeholder={t("留空按题库原顺序取样", "Leave blank to take samples in dataset order")} />
            </label>
            <label className="field"><span>{t("温度", "Temperature")}</span>
              <input name="temperature" type="number" min={0} max={2} step="any" defaultValue={quality?.temperature ?? ""}
                placeholder={t("端点默认值", "Endpoint default")} />
            </label>
            <label className="field"><span>Top P</span>
              <input name="top_p" type="number" min={0.000001} max={1} step="any" defaultValue={quality?.top_p ?? ""}
                placeholder={t("端点默认值", "Endpoint default")} />
            </label>
            <label className="field"><span>{t("生成种子", "Generation seed")}</span>
              <input name="seed" type="number" min={0} max={2147483647} defaultValue={quality?.seed ?? ""}
                placeholder={t("端点默认值", "Endpoint default")} />
            </label>
            <label className="field"><span>{t("频率惩罚", "Frequency penalty")}</span>
              <input name="frequency_penalty" type="number" min={-2} max={2} step="any" defaultValue={quality?.frequency_penalty ?? ""}
                placeholder={t("端点默认值", "Endpoint default")} />
            </label>
            <label className="field"><span>{t("存在惩罚", "Presence penalty")}</span>
              <input name="presence_penalty" type="number" min={-2} max={2} step="any" defaultValue={quality?.presence_penalty ?? ""}
                placeholder={t("端点默认值", "Endpoint default")} />
            </label>
            <label className="field field-wide"><span>{t("系统提示词", "System prompt")}</span>
              <textarea name="system" rows={2} maxLength={65536} defaultValue={quality?.system_prompt ?? ""} />
            </label>
          </div>
        </details>}
      </div>
      <details className="connection-options">
        <summary>{t("配置说明与示例", "Settings and examples")}</summary>
        {kind === "quality" ? <>
          <p>{t("题量先按子集筛选，再受单个题库的上限约束。若选择合计模式，则最后对所有题库一起限题。", "Per-subset limits apply before individual benchmark caps. A combined limit applies last across all benchmarks.")}</p>
          <p>{t("例如 3 个子集各取 5 题、每题重复 2 次，最多发送 30 个请求。并发 8 表示最多 8 个请求同时等待回答。", "Three subsets × 5 samples × 2 repeats produce up to 30 requests. Batch size 8 allows 8 simultaneous requests.")}</p>
          <p>{t("抽样种子决定抽哪些题，生成种子影响模型如何回答。对比量化前后时，保持题库版本、样本和推理设置一致。", "The sampling seed selects questions. The generation seed affects answers. For quantization comparisons, keep revisions, samples and generation settings identical.")}</p>
          <p>{t("温度越低，生成通常越稳定。Top P 限制候选的累计概率，Top K 限制候选数量。频率惩罚按出现次数抑制重复，存在惩罚只看是否出现过。", "Lower temperatures usually reduce variation. Top P limits probability mass and Top K limits candidate count. Frequency penalty uses occurrence counts. Presence penalty checks if a token appeared.")}</p>
          <p>{t("填写系统提示词会覆盖题库原有的系统指令。未填的推理参数沿用模型服务默认值。", "A system prompt overrides benchmark system instructions. Blank generation fields use endpoint defaults.")}</p>
        </> : <>
          <p>{t("并发 1, 4 配合正式请求 10, 20，会分两档共发 30 个正式请求。并发是同时在途的上限，速率是每秒发出的目标数量。", "Concurrency 1, 4 with counts 10, 20 sends 30 measured requests over two levels. Concurrency caps in-flight requests. Rate targets requests sent per second.")}</p>
          <p>{t("预热用于让模型进入工作状态。每档先完成预热，再统计正式请求。固定语料按目标长度生成，普通题库按输入长度过滤。", "Warm-up completes before measurement at each level. Reference prompts target a length. Dataset prompts are filtered by length.")}</p>
          <p>{t("最小输出要求接口支持 min_tokens。最大输出是上限。达到上限会标记截断，同时计入性能吞吐。", "A minimum requires min_tokens support. Hitting the output cap is marked as truncated and counts toward throughput.")}</p>
          <p>{t("首输出含思考，首正文仅看可见回答。TPOT 衡量首输出后平均每个 Token 用时。P95 表示至少 95% 的有效观测不超过该值。", "TTFT includes reasoning. First answer tracks visible text. TPOT is mean time per token after the first. At least 95% of valid observations fall at or below P95.")}</p>
        </>}
      </details>
      {error && <p className="error" role="alert">{error}</p>}
      {modelRequired && <p className="quiet">{modelRequired}</p>}
      {!modelRequired && missingTokenizer && <p className="attention" role="status">
        {t("请填写 Tokenizer 路径后启动。", "Enter the tokenizer directory to start.")}
      </p>}
      {running && <p className="quiet">{t("有任务正在执行，可以继续查看已有结果。", "A task is running. Existing results are still available.")}</p>}
      <details className="connection-options" onToggle={e => {
        setPreview(e.currentTarget.open ? new FormData(e.currentTarget.closest("form")!) : undefined);
      }}>
        <summary>{t("查看请求与时间估算", "Preview request and time estimates")}</summary>
        {preview && summarize(preview).map((line,i) => <p className={i===4 ? "attention" : "quiet"} key={i}>{line}</p>)}
      </details>
      <div className="actions workflow-actions">
        <button type="submit" value="run" disabled={!!pending || unsupportedMode || running || invalidDataset || !!modelRequired || missingTokenizer}>
          {pending === "run" ? t("正在启动", "Starting") : kind === "quality"
            ? t("启动模型评估", "Start evaluation") : t("启动性能测试", "Start performance test")}
        </button>
        <button type="submit" value="save" className="secondary" disabled={!!pending || invalidDataset}>
          {pending === "save" ? t("正在保存", "Saving") : usingBuiltIn ? t("另存为方案", "Save as a personal plan") : t("保存方案", "Save plan")}
        </button>
      </div>
    </form>
  );
}
