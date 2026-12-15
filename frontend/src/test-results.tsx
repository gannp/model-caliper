import { useEffect, useState, type ReactNode } from "react";
import { api, downloadComparison, downloadTest, selectedBenchmarks, type IndependentRun, type QualityTest, type TestComparison, type TestReport } from "./api";
import type { Deployment, ThinkingMode } from "./api";
import { ThinkingSelector, modeLabels, supportsMode } from "./thinking";
import { datasetLabel, datasetSource } from "./dataset-filters";
import { kindLabels, performanceDatasets } from "./test-form";
import { useLocale } from "./i18n";
import { outcomeLabel, performanceColumns, runStatus } from "./result-labels";

const value = (raw: number | null | undefined) => raw == null ? "—" : raw.toFixed(2);

function ScoreCell({ result, metric }: { result: TestReport["cases"][number]["result"]; metric?: string | null }) {
  const { t } = useLocale();
  if (!result) return <td>{t("未记录", "Not recorded")}</td>;
  if (result.metric_value != null) return <td>
    <span className="result">{metric} {value(result.metric_value)}</span>
    {result.observation.answer && <pre>{result.observation.answer}</pre>}
  </td>;
  const status = result.score_error ? t("评分未完成", "Scoring incomplete") + " · " + result.score_error
    : result.correct === null
    ? (result.observation.outcome === "ok" ? t("未评分", "Unscored") : outcomeLabel(result.observation.outcome, t))
    : result.correct ? t("正确", "Correct") : t("错误", "Incorrect");
  return <td>
    <span className={"result " + (result.correct === null ? "unknown" : result.correct ? "positive" : "negative")}>{status}</span>
    {result.observation.limit_detail && <small>{result.observation.limit_detail}</small>}
    {result.observation.unfinished_thinking && <small> · {t("思考未结束", "Reasoning unfinished")}</small>}
    {result.observation.usage && <small className="quiet"> · {t("输出", "Output")} {result.observation.usage.completion_tokens}
      {result.observation.usage.reasoning_tokens != null && <> · {t("其中思考", "Reasoning")} {result.observation.usage.reasoning_tokens}</>}</small>}
    {result.observation.answer && <pre>{result.observation.answer}</pre>}
  </td>;
}

function AnswerTable<T>({ rows, headers, renderRow }: {
  rows: T[];
  headers: string[];
  renderRow: (row: T, index: number) => ReactNode;
}) {
  const { t } = useLocale();
  const [page, setPage] = useState(0);
  const pageSize = 50;
  const start = page * pageSize;
  const end = Math.min(start + pageSize, rows.length);
  if (!rows.length) return null;
  return <>
    {rows.length > pageSize && <div className="actions answer-pages" aria-label={t("逐题结果分页", "Question result pages")}>
      <button className="secondary" type="button" disabled={page === 0} onClick={() => setPage(page - 1)}>{t("上一页", "Previous")}</button>
      <span className="quiet" aria-live="polite">{start + 1}–{end} / {rows.length}</span>
      <button className="secondary" type="button" disabled={end === rows.length} onClick={() => setPage(page + 1)}>{t("下一页", "Next")}</button>
    </div>}
    <div className="table-scroll table-frame"><table className="answers">
      <thead><tr>{headers.map((header) => <th key={header} scope="col">{header}</th>)}</tr></thead>
      <tbody>{rows.slice(start, end).map((row, index) => renderRow(row, start + index))}</tbody>
    </table></div>
  </>;
}

function PerformanceTable({ rows }: { rows: Array<{ label: string; row: TestReport["performance"][number] }> }) {
  const { t } = useLocale();
  return (
    <div className="table-scroll table-frame">
      <table className="performance-table">
        <thead><tr>{[t("并发", "Concurrency"), t("运行", "Run"), ...performanceColumns(t)]
          .map((title) => <th scope="col" key={title}>{title}</th>)}</tr></thead>
        <tbody>{rows.map(({ label, row }) => (
          <tr key={label + row.concurrency}>
            <th scope="row">C{row.concurrency}</th><td>{label}</td><td>{row.successful} / {row.planned}</td>
            <td>{value(row.p95_ttft_ms)}</td><td>{value(row.p95_first_answer_ms)}
              {row.visible_answers != null && <small className="quiet"> · {row.visible_answers}/{row.planned}
                {row.visible_answers === 0 ? t(" 无正文", " no answer") : row.visible_answers < 20 ? t(" 小样本", " small sample") : ""}</small>}
            </td>
            <td>{value(row.p95_e2e_ms)}</td><td>{value(row.p95_tpot_ms)}</td>
            <td>{row.usage_covered_successes} / {row.successful}</td><td>{value(row.mean_prompt_tokens)}</td>
            <td>{value(row.mean_completion_tokens)}</td><td>{value(row.output_tokens_per_s)}</td>
            <td>{value(row.requests_per_s)}</td><td>{value(row.total_tokens_per_s)}</td>
            <td>{value(row.mean_ttft_ms)}</td><td>{value(row.mean_e2e_ms)}</td><td>{value(row.mean_tpot_ms)}</td>
            <td>{Object.entries(row.outcomes).map(([key, count]) => outcomeLabel(key, t) + " " + count).join(t("，", ", ")) || "—"}</td>
          </tr>
        ))}</tbody>
      </table>
    </div>
  );
}

type FollowUp = {
  deployments: Deployment[];
  active: boolean;
  onStarted: (run: IndependentRun) => void;
};

function Diagnostics({ report, deployments, active, onStarted }: FollowUp & { report: TestReport }) {
  const { t } = useLocale();
  const { run, output } = report;
  const model = deployments.find(d => d.id === run.test.deployment.id);
  const [mode, setMode] = useState<ThinkingMode>(run.test.settings.thinking_mode === "legacy_on" ? "default" : run.test.settings.thinking_mode);
  const [tokens, setTokens] = useState([8192,16384,32768].find(v => v > (run.test.settings.max_output_tokens ?? 4096)) ?? 32768);
  const [pending, setPending] = useState(false);
  const [error, setError] = useState("");
  const [capped, setCapped] = useState(run.diagnostic || run.purpose === "pilot");
  const n = capped ? output.truncated : (report.datasets ?? []).reduce((sum, _group, index) =>
    sum + Math.min(3, report.cases.filter(c => c.dataset_index === index && ["ok", "truncated"].includes(c.result?.observation.outcome ?? "")).length), 0);
  const canRescore = report.cases.some(c => c.result?.score_error);
  const conflict = output.thinking_status === "conflict";
  const control = run.purpose === "control";
  const details = control ? report.evidence :
    report.evidence.filter(e => e.concurrency && !report.performance.some(level => level.concurrency === e.concurrency));
  const confirmed = control && report.evidence.length === 6 && report.evidence.every(e => e.observation.outcome === "ok" &&
    (e.requested_mode === "on" ? e.observation.reasoning_observed :
     e.requested_mode === "off" ? e.observation.usage?.reasoning_tokens === 0 && !e.observation.reasoning_observed : true));
  async function launch(rescore: boolean) {
    setError(""); setPending(true);
    try {
      onStarted(await (rescore ? api.rescore(run.id) : api.pilot(run.id, run.test.deployment.id, tokens, mode, capped ? "capped" : "sample")));
    } catch (e) { setError(e instanceof Error ? e.message : String(e)); }
    finally { setPending(false); }
  }
  return <>
    {control ? <p className={confirmed ? "quiet" : "attention"}>{confirmed
      ? t("两题均观察到开启后有思考，关闭后接口报告 0 个思考 Token。", "Both prompts showed reasoning when on and zero reasoning tokens when off.")
      : t("开关效果尚未证实，请核对各模式结果和服务配置。", "Switch not verified. Check the observations and endpoint settings.")}</p>
    : <div className="report-summary">
      <div><span>{t("思考模式", "Thinking mode")}</span><strong>{t(...modeLabels[run.test.settings.thinking_mode])}</strong>
        <small>{output.thinking_status === "reported_zero" ? t("接口报告思考为 0", "Zero reasoning reported")
          : output.thinking_status === "unknown" ? t("无法确认", "Unverified")
          : t("观察到思考", "Reasoning observed") + " " + output.reasoning_observed}</small></div>
      <div><span>{t("有正文 / 已记录", "Visible / recorded")}</span><strong>{output.visible} / {run.finished_requests}</strong>
        <small>{t("达到输出上限", "Output cap reached")} {output.truncated}</small></div>
      <div><span>{t("思考 / 输出 Token", "Reasoning / output tokens")}</span>
        <strong>{output.reasoning_tokens ?? "—"} / {output.usage_covered ? output.completion_tokens : "—"}</strong>
        <small>{t("用量覆盖", "Usage coverage")} {output.usage_covered} / {run.finished_requests}</small></div>
      {run.test.settings.kind === "quality" && <div><span>{t("评分覆盖", "Scoring coverage")}</span>
        <strong>{report.scored_cases} / {report.cases.length}</strong>
        {report.datasets?.every(g => !g.metric_name) && <small>{t("预算内答对","Correct within budget")} {report.correct_cases} / {report.cases.length}</small>}
        <small>{t("评分异常", "Scoring errors")} {run.scoring_errors} · {t("跳过", "Skipped")} {run.skipped_scoring}</small></div>}
    </div>}
    {!!details.length && <div className="table-scroll">
      {!control && <p className="attention">{t("未完成档位仅保留请求明细，不计入吞吐。","Requests from unfinished levels are excluded from throughput.")}</p>}
      <table><thead><tr><th>#</th><th>{t("思考模式","Thinking mode")}</th><th>{t("并发","Concurrency")}</th>
        <th>{t("结果","Outcome")}</th><th>{t("思考 Token","Reasoning tokens")}</th><th>{t("输出 Token","Output tokens")}</th><th>{t("正文","Answer")}</th></tr></thead>
        <tbody>{details.map(({ requested_mode, sequence, concurrency, observation: o }) =>
          <tr key={sequence}><td>{sequence}</td><td>{t(...modeLabels[requested_mode ?? run.test.settings.thinking_mode])}</td>
          <td>{concurrency}</td><td>{outcomeLabel(o.outcome,t)} {o.limit_detail ?? ""} {o.http_status ?? ""}</td>
          <td>{o.usage?.reasoning_tokens ?? (o.reasoning_observed ? t("已观察","Observed") : "—")}</td><td>{o.usage?.completion_tokens ?? "—"}</td>
          <td>{o.answer.slice(0,100) || "—"}{o.answer.length > 100 && "…"}</td></tr>)}</tbody>
      </table></div>}
    {conflict && <p className="attention">{t("关闭思考后仍观察到思考，本次结果不可直接对比。", "Reasoning still observed despite the off setting. Comparison disabled.")}</p>}
    {canRescore && <button type="button" className="secondary" disabled={pending || active} onClick={() => launch(true)}>
      {t("仅重评异常题（不调用模型）", "Rescore failed items only (no model calls)")}</button>}
    {run.test.settings.kind === "quality" && !!report.cases.length && <details className="connection-options">
      <summary>{t("思考预算试测", "Reasoning budget pilot")}</summary>
      <p className="quiet">{t("使用本次冻结样本，单并发、流式。每库最多 3 题，优先 1 道正常、2 道触顶。试测独立保存，不计入正式对比。",
        "Streams frozen samples one at a time. Up to three per benchmark, prioritizing one completed and two capped. Saved separately and excluded from comparisons.")}</p>
      <div className="form-grid">
        <ThinkingSelector deployment={model} mode={mode} onChange={setMode} />
        <label className="field"><span>{t("最大输出 Token", "Max output tokens")}</span>
          <select value={tokens} onChange={e => setTokens(Number(e.target.value))}>
            {[4096,8192,16384,32768,65536].map(v => <option key={v} value={v}>{v/1024}K</option>)}
          </select>
        </label>
      </div>
      <label className="check"><input type="checkbox" checked={capped} onChange={e=>setCapped(e.target.checked)}/>
        {t("只重试本次触顶题", "Retry only capped samples")}</label>
      {!model && <p className="attention">{t("原模型配置不存在", "Original model unavailable")}</p>}
      {n > 60 && <p className="attention">{t("每次试测最多 60 题。", "Each pilot is limited to 60 samples.")}</p>}
      <button type="button" disabled={!model || !supportsMode(model,mode) || pending || active || !n || n>60}
        onClick={() => launch(false)}>{t(`启动试测（${n} 次请求）`, `Start pilot (${n} requests)`)}</button>
    </details>}
    {error && <p className="error" role="alert">{error}</p>}
  </>;
}

function TestDetail({ run, onReuse, onBack, ...followUp }: FollowUp & { run: IndependentRun; onReuse: (settings: QualityTest) => void; onBack: () => void }) {
  const { t, language, locale } = useLocale();
  const [report, setReport] = useState<TestReport>();
  const [error, setError] = useState("");
  useEffect(() => {
    if (run.status === "running") return;
    let current = true;
    api.testReport(run.id).then((data) => {
      if (current) setReport(data);
    }).catch((failure) => {
      if (current) setError(failure.message);
    });
    return () => { current = false; };
  }, [run.id, run.status]);

  const spec = run.test.settings;
  const [kindZh, kindEn] = kindLabels[spec.kind];
  return (
    <section className="panel" aria-label={t("任务详情", "Task details")}>
      <div className="section-bar">
        <h2>{spec.name}</h2>
        <div className="actions">
          <span className="status">{runStatus(run, t)}</span>
          <button type="button" className="secondary" onClick={onBack}>{t("返回结果列表", "Back to results list")}</button>
          {spec.kind === "quality" && !run.diagnostic && run.purpose !== "pilot" && run.status !== "running" && <button type="button" className="secondary"
            onClick={() => onReuse(spec)}>{t("复用配置", "Reuse configuration")}</button>}
        </div>
      </div>
      <p className="quiet">
        {run.test.deployment.name} · {t(kindZh, kindEn)} · {run.finished_requests}/{run.planned_requests} {t("个已记录请求", "requests recorded")}
        {run.simulated && " · " + t("模拟接口", "Simulated endpoint")}
      </p>
      <details className="connection-options">
        <summary>{t("查看本次配置", "View configuration")}</summary>
        {run.reasoning_parameters != null && <p className="quiet">{t("思考请求字段","Reasoning parameters")}{" "}
          <code>{Object.keys(run.reasoning_parameters).length ? JSON.stringify(run.reasoning_parameters) : t("未发送","Omitted")}</code></p>}
        {spec.kind === "quality"
          ? <>
            {selectedBenchmarks(spec).map((item) => <p className="quiet" key={JSON.stringify([item.dataset_id, item.dataset_revision])}>
              {t("题库", "Benchmark")} {datasetLabel(item.dataset_id)} / {datasetLabel(item.dataset_revision)} · {t("子集", "Subsets")} {item.subsets?.join(" / ") || t("全部", "All")}
              {item.sample_limit != null && ` · ${t("题数上限", "Question limit")} ${item.sample_limit}`}
              {item.stratified && ` · ${t("按子集分层", "Stratified by subset")}`}
            </p>)}
            <p className="quiet">{spec.limit_scope === "subset" ? t("每个子集样本上限", "Samples per subset") : t("样本数总上限", "Overall sample limit")} {spec.sample_limit ?? t("不限", "No limit")} · {t("抽样种子", "Sampling seed")} {spec.sample_seed ?? t("原顺序", "Dataset order")}</p>
            <p className="quiet">{t("评估并发数", "Batch size")} {spec.eval_batch_size} · {t("每题重复次数", "Repeats")} {spec.repeats} · {spec.stream ? t("流式", "Streaming") : t("非流式", "Non-streaming")}
              {spec.top_k != null && ` · Top K ${spec.top_k}`}
              {spec.reasoning_effort && ` · ${t("推理强度", "Reasoning effort")} ${spec.reasoning_effort}`}
              {spec.strict_scoring && t(" · 严格评分", " · Strict scoring")}</p>
            <p className="quiet">{t("温度", "Temperature")} {spec.temperature ?? t("端点默认", "Endpoint default")} · Top P {spec.top_p ?? t("端点默认", "Endpoint default")}
              {spec.seed != null && ` · ${t("生成种子", "Generation seed")} ${spec.seed}`}
              {spec.frequency_penalty != null && ` · ${t("频率惩罚", "Frequency penalty")} ${spec.frequency_penalty}`}
              {spec.presence_penalty != null && ` · ${t("存在惩罚", "Presence penalty")} ${spec.presence_penalty}`}</p>
            {spec.system_prompt && <pre className="saved-prompt">{spec.system_prompt}</pre>}
          </>
          : <>
              <p className="quiet">{t("测试数据集", "Workload dataset")} {t(...performanceDatasets[spec.dataset ?? "fixed"])}</p>
              {spec.request_rate != null && <p className="quiet">{spec.rate_mode === "poisson" ? t("泊松到达", "Poisson arrivals") : t("固定间隔", "Fixed interval")}</p>}
              {report?.performance.length ? <p className="quiet">{report.performance[0].metric_version !== "v1"
                ? report.performance[0].metric_version + t(" · 正常触顶计入吞吐，P95 按排序取值。", " · Output caps count toward throughput. P95 uses nearest rank.")
                : t("统计 v1 · 排除截断，P95 使用插值。", "Metrics v1 · Excludes truncations. P95 uses interpolation.")}</p> : null}
              <p className="quiet">{t("并发", "Concurrency")} {spec.concurrency.join(" / ")} · {t("每档请求", "Requests per level")} {[spec.requests_per_level].flat().join(" / ")} · {t("预热", "Warm-up")} {[spec.warmup_requests].flat().join(" / ")}
                {spec.request_rate != null && ` · ${t("限速", "Rate limit")} ${spec.request_rate} ${t("请求/秒", "req/s")}`}
                {spec.min_output_tokens != null && ` · ${t("最小输出 Token", "Minimum output tokens")} ${spec.min_output_tokens}`}
              </p>
              {spec.dataset === "reference_corpus" && <p className="quiet">{t("目标输入", "Target input")} {spec.max_prompt_length} Token</p>}
              {spec.prompt && <pre className="saved-prompt">{spec.prompt}</pre>}
            </>}
        <p className="quiet">{t("最大输出", "Max output")} {spec.max_output_tokens == null ? t("服务端默认", "Server default") : spec.max_output_tokens + " Token"} · {t("单请求超时", "Request timeout")} {(spec.request_deadline_s / 60).toLocaleString(locale, { maximumFractionDigits: 6 })} {t("分钟", "min")}</p>
      </details>
      {run.status === "running" && (run.phase === "loading_workload"
        ? <p className="quiet" role="status">{t("正在准备压测输入。", "Preparing performance inputs.")}</p>
        : run.phase === "loading_dataset"
        ? <p className="quiet" role="status">{t("正在检查题库缓存。首次运行需要下载。", "Checking the benchmark cache. Data downloads on first use.")}</p>
        : <progress aria-label={t("任务进度", "Task progress")} max={run.planned_requests} value={run.finished_requests} />)}
      {(run.purpose === "pilot" || (run.diagnostic && spec.kind === "quality")) && <p className="attention">{t("预算诊断样本，不参与正式对比。", "Diagnostic sample, excluded from comparisons.")}</p>}
      {run.status === "running" && <p aria-live="polite" className="quiet">
        {spec.kind === "performance" && <>{t("预热", "Warm-up")} {run.warmups_finished}/{run.warmups_planned} · </>}
        {t("在途", "In flight")} {run.in_flight} · {t("已返回", "Returned")} {run.returned} · {t("已保存", "Saved")} {run.finished_requests}
      </p>}
      {run.purpose === "rescore" && <p className="quiet">{t("重评版本，沿用上次响应，新增模型请求 0。","Score revision using prior responses, no new model calls.")}</p>}
      {run.writer_backpressure && <p className="attention">{t("写入队列出现积压，发压速率可能受客户端限制。", "Writer queue saturated. Request pacing may be client-limited.")}</p>}
      {run.status === "interrupted" && <p className="attention">{t("中断前已保存的明细仍可查看。未保存的请求状态未知，不会自动重发。","Saved rows are retained. Unsaved request outcomes are unknown and will not be retried.")}</p>}
      {run.error && <p className="attention">{run.error}</p>}
      {error && <p className="error" role="alert">{error}</p>}
      {report && report.run.id === run.id && <>
        <Diagnostics report={report} {...followUp} />
        <div className="run-state downloads">
          <a href={downloadTest(run.id, "html")}>{t("下载 HTML", "Download HTML")}</a>
          <a href={downloadTest(run.id, "csv")}>{t("下载 CSV", "Download CSV")}</a>
          <a href={downloadTest(run.id, "json")}>{t("原始 JSON", "Raw JSON")}</a>
        </div>
        {spec.kind === "quality" ? <>
          <h3>{t("逐题评分", "Per-question scores")}</h3>
          {report.run.dataset && <p className="quiet digest" title={report.run.dataset.sha256}>
            {datasetLabel(report.run.dataset.id)} / {datasetLabel(report.run.dataset.revision)} · SHA-256 {report.run.dataset.sha256.slice(0, 12)}
            {report.run.dataset.source && " · " + datasetSource(report.run.dataset, language)}
            {report.run.dataset.upstream_revision && ` · ${t("数据源版本", "Source revision")} ${report.run.dataset.upstream_revision}`}
          </p>}
          <p className="quiet">{t("已记录", "Recorded")} {report.run.finished_requests} / {report.cases.length} · {t("已评分", "Scored")} {report.scored_cases}
            {(report.datasets?.length ?? 0) < 2 && (report.metric_name
              ? ` · ${t("平均", "Mean")} ${report.metric_name} ${value(report.metric_mean)}` : ` · ${t("答对", "Correct")} ${report.correct_cases}`)}</p>
          {(report.datasets?.length ?? 0) > 1 && <div className="report-summary">
            {report.datasets?.map((group) => <div key={JSON.stringify([group.dataset.id, group.dataset.revision])} title={group.dataset.sha256}>
              <span>{datasetLabel(group.dataset.id)} / {datasetLabel(group.dataset.revision)} · {group.sample_count} {t("题", "samples")}</span>
              <small>{t("已评分", "Scored")} {group.scored_cases}/{group.sample_count} · {t("截断", "Capped")} {group.truncated}</small>
              <strong>{group.metric_name ? `${group.metric_name} ${value(group.metric_mean)}`
                : `${t("答对", "Correct")} ${group.correct_cases} / ${group.scored_cases}`}</strong>
            </div>)}
          </div>}
          <AnswerTable rows={report.cases} headers={[t("题目", "Question"), t("参考答案", "Reference answer"), t("回答与评分", "Answer and score")]}
            renderRow={(row, index) => {
              const group = report.datasets?.[row.dataset_index ?? 0];
              return <tr key={index}>
                <th scope="row"><strong>{row.id}</strong>{spec.kind === "quality" && spec.repeats > 1 && ` · ${index % spec.repeats + 1}/${spec.repeats}`}{row.subset && <small className="quiet"> · {row.subset}</small>}
                  {group && (report.datasets?.length ?? 0) > 1 && <p className="quiet">{datasetLabel(group.dataset.id)} / {datasetLabel(group.dataset.revision)}</p>}
                  <p>{row.prompt}</p>
                </th>
                <td><code>{row.expected}</code></td><ScoreCell result={row.result} metric={group?.metric_name ?? report.metric_name} />
              </tr>;
            }} />
        </> : run.purpose === "control" ? null : <>
          <h3>{t("性能结果", "Performance results")}</h3>
          {report.performance[0]?.reference_sizing === "estimate" && <p className="attention">
            {t("缺少预热用量，输入长度按字符估算。", "Warm-up usage was unavailable. Input length was estimated from characters.")}
          </p>}
          {report.performance[0]?.reference_sizing === "warmup" && <p className="quiet">
            {t("输入长度已按首次预热用量校准，实际平均输入见下表。", "Prompts were sized from the first warm-up. Actual average input is shown below.")}
          </p>}
          {report.performance[0]?.reference_sizing === "tokenizer" && <p className="quiet">
            {t("输入长度按本地分词器和聊天模板计算。", "Prompts were sized using the local tokenizer and chat template.")}
          </p>}
          {report.performance.length ? <PerformanceTable rows={report.performance.map((row) => ({ row, label: t("本次运行", "Current run") }))} />
            : <p className="quiet">{t("暂无已记录的性能档位。", "No performance levels recorded.")}</p>}
        </>}
      </>}
    </section>
  );
}

function ComparisonScores({ q, metric }: { q: TestComparison["quality"]; metric: TestComparison["metric"] }) {
  const { t } = useLocale();
  return <>
    {q && <><div className="report-summary">
      <div><span>{t("左侧答对 / 已评分", "Left correct / scored")}</span><strong>{q.baseline_correct} / {q.baseline_scored}</strong></div>
      <div><span>{t("右侧答对 / 已评分", "Right correct / scored")}</span><strong>{q.candidate_correct} / {q.candidate_scored}</strong></div>
      <div><span>{t("由对变错 / 由错变对", "Regressions / improvements")}</span><strong>{q.regressions} / {q.improvements}</strong></div>
      <div><span>{t("右侧分数变化 · 百分点", "Right score change · percentage points")}</span><strong>{value(q.paired_drop_pp === null ? null : -q.paired_drop_pp)}</strong></div>
    </div>
    <p className="quiet">{t(`可配对 ${q.paired_cases}/${q.total_cases} 题。`, `${q.paired_cases}/${q.total_cases} questions could be paired.`)}</p></>}
    {metric && <>
      <div className="report-summary">
        <div><span>{t("左侧", "Left")} {metric.name}</span><strong>{value(metric.left_mean)}</strong></div>
        <div><span>{t("右侧", "Right")} {metric.name}</span><strong>{value(metric.right_mean)}</strong></div>
        <div><span>{t("右侧减左侧", "Right minus left")}</span><strong>{value(metric.difference)}</strong></div>
      </div>
      <p className="quiet">{t(`均值取自双方都有评分的 ${metric.paired_cases} 题。`, `Means use the ${metric.paired_cases} questions scored in both runs.`)}</p>
    </>}
  </>;
}

function ComparisonView({ result, onBack }: { result: TestComparison; onBack: () => void }) {
  const { t } = useLocale();
  return (
    <section className="panel" aria-label={t("结果对比", "Result comparison")}>
      <div className="section-bar">
        <h2>{result.kind === "quality" ? t("模型评估对比", "Model evaluation comparison") : t("性能测试对比", "Performance comparison")}</h2>
        <div className="downloads">
          <button type="button" className="secondary" onClick={onBack}>{t("返回结果列表", "Back to results list")}</button>
          <a href={downloadComparison(result.left.id, result.right.id, "html")}>{t("下载对比报告", "Download comparison")}</a>
          <a href={downloadComparison(result.left.id, result.right.id, "json")}>{t("对比 JSON", "Comparison JSON")}</a>
        </div>
      </div>
      <div className="pair">
        {[result.left, result.right].map((run, index) => <div key={run.id}>
          <span>{index === 0 ? t("左侧运行", "Left run") : t("右侧运行", "Right run")}</span>
          <strong>{run.test.settings.name}</strong>
          <small>{run.test.deployment.name}</small>
        </div>)}
      </div>
      {result.kind === "quality" && <>
        {result.left.dataset && <p className="quiet">{datasetLabel(result.left.dataset.id)} / {datasetLabel(result.left.dataset.revision)}</p>}
        {(result.datasets?.length ?? 0) > 1 ? result.datasets?.map((group) => <section key={JSON.stringify([group.dataset.id, group.dataset.revision])}>
          <h3>{datasetLabel(group.dataset.id)} / {datasetLabel(group.dataset.revision)}</h3>
          <ComparisonScores q={group.quality} metric={group.metric} />
        </section>) : <ComparisonScores q={result.quality} metric={result.metric} />}
        <h3>{t("逐题对比", "Per-question comparison")}</h3>
        <AnswerTable rows={result.cases} headers={[t("题目 / 参考答案", "Question / reference"), t("左侧运行", "Left run"), t("右侧运行", "Right run")]}
          renderRow={(row, index) => {
            const group = result.datasets?.[row.dataset_index ?? 0];
            const metric = group?.metric?.name ?? result.metric?.name;
            return <tr key={index}>
              <th scope="row"><strong>{row.case.id}</strong>
                {group && (result.datasets?.length ?? 0) > 1 && <p className="quiet">{datasetLabel(group.dataset.id)} / {datasetLabel(group.dataset.revision)}</p>}
                <p>{row.case.prompt}</p><code>{row.case.expected}</code>
              </th>
              <ScoreCell result={row.baseline} metric={metric} /><ScoreCell result={row.candidate} metric={metric} />
            </tr>;
          }} />
      </>}
      {result.kind === "performance" && <>
        {(result.left_only_levels.length > 0 || result.right_only_levels.length > 0) &&
          <p className="quiet">{t("仅左侧档位", "Left-only levels")} {result.left_only_levels.join(" / ") || "—"} · {t("仅右侧档位", "Right-only levels")} {result.right_only_levels.join(" / ") || "—"}</p>}
        <PerformanceTable rows={result.levels.flatMap((pair) =>
          [{ row: pair.left, label: t("左侧", "Left") }, { row: pair.right, label: t("右侧", "Right") }])} />
      </>}
    </section>
  );
}

export function TestResults({ runs, openId, onOpen, onReuse, ...followUp }: FollowUp & {
  runs: IndependentRun[];
  openId?: string;
  onOpen: (id: string | undefined) => void;
  onReuse: (settings: QualityTest) => void;
}) {
  const { t, locale } = useLocale();
  const [checked, setChecked] = useState<string[]>([]);
  const [comparison, setComparison] = useState<TestComparison>();
  const [comparing, setComparing] = useState(false);
  const [error, setError] = useState("");
  const opened = runs.find((run) => run.id === openId);

  function toggle(id: string) {
    setComparison(undefined);
    setError("");
    setChecked((current) => current.includes(id) ? current.filter((key) => key !== id) : [...current, id]);
  }

  async function compare() {
    if (checked.length !== 2) return;
    setError("");
    setComparing(true);
    try {
      setComparison(await api.compareTests(checked[0], checked[1]));
    } catch (failure) {
      setError(failure instanceof Error ? failure.message : t("比较失败", "Comparison failed"));
    } finally {
      setComparing(false);
    }
  }

  if (comparison) return <ComparisonView key={comparison.left.id + comparison.right.id} result={comparison}
    onBack={() => { setComparison(undefined); onOpen(undefined); }} />;
  if (opened) return <TestDetail {...followUp} key={opened.id} run={opened} onReuse={onReuse} onBack={() => onOpen(undefined)} />;

  return <section className="panel">
      <div className="section-bar">
        <h2>{t("测试记录", "Test records")}</h2>
        {runs.length > 0 && <div className="actions">
          <button type="button" onClick={compare} disabled={checked.length !== 2 || comparing}>
            {comparing ? t("正在比较", "Comparing") : t(`比较选中结果（${checked.length}）`, `Compare selected (${checked.length})`)}
          </button>
        </div>}
      </div>
      {error && <p className="error" role="alert">{error}</p>}
      {!runs.length && <p className="quiet">{t("暂无测试记录。", "No test records yet.")}</p>}
      {runs.length > 0 && <div className="table-scroll table-frame"><table>
        <thead><tr><th scope="col">{t("选择", "Select")}</th><th scope="col">{t("任务", "Task")}</th>
          <th scope="col">{t("模型", "Model")}</th><th scope="col">{t("状态", "Status")}</th>
          <th scope="col">{t("已记录 / 计划", "Recorded / planned")}</th><th scope="col">{t("时间", "Time")}</th>
          <th scope="col">{t("操作", "Action")}</th></tr></thead>
        <tbody>{runs.map((run) => {
          const action = run.status === "running" ? t("查看进度", "View progress") : t("查看报告", "View report");
          const tone = run.status === "failed" ? "negative" : run.status === "partial" || run.status === "interrupted" ? "unknown" : "";
          return <tr key={run.id}>
            <td><input type="checkbox" aria-label={t("比较", "Compare") + " " + run.test.settings.name}
              checked={checked.includes(run.id)}
              disabled={comparing || run.diagnostic || run.purpose === "pilot" || run.status === "running" || (checked.length >= 2 && !checked.includes(run.id))}
              onChange={() => toggle(run.id)} /></td>
            <th scope="row">{run.test.settings.name}</th>
            <td>{run.test.deployment.name}</td>
            <td><span className={`status ${tone}`}>{runStatus(run, t)}</span>{run.simulated && " · " + t("模拟", "Simulated")}</td>
            <td>{run.finished_requests}/{run.planned_requests}</td>
            <td>{new Date(run.started_at).toLocaleString(locale)}</td>
            <td><button type="button" className="text-button" aria-label={`${action} ${run.test.settings.name}`}
              onClick={() => onOpen(run.id)}>{action}</button></td>
          </tr>;
        })}</tbody>
      </table></div>}
    </section>;
}
