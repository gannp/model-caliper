import { useEffect, useId, useRef, useState, type FormEvent } from "react";
import { api, type Deployment, type DeploymentInput } from "./api";
import { useLocale } from "./i18n";

function field(data: FormData, name: string): string {
  return String(data.get(name) ?? "").trim();
}

export function RequiredMark() {
  return <span className="required-mark" aria-hidden="true">*</span>;
}

export function RequiredHint() {
  const { t } = useLocale();
  return <p className="required-hint"><RequiredMark /> {t("为必填项", "Required fields")}</p>;
}

function Field({ label, name, initial, placeholder, type = "text", optional = false }: {
  label: string; name: string; initial?: string | number | null; placeholder?: string; type?: string; optional?: boolean;
}) {
  const { t } = useLocale();
  return (
    <label className="field">
      <span>{label}{optional ? <small>{t("选填", "Optional")}</small> : <RequiredMark />}</span>
      <input name={name} type={type} defaultValue={initial ?? undefined} min={type === "number" ? 1 : undefined}
        placeholder={placeholder} required={!optional} maxLength={type === "text" ? 160 : undefined} />
    </label>
  );
}

function ModelSummary({ model }: { model: Deployment }) {
  const { t } = useLocale();
  const devices = model.device_type && model.device_count ? `${model.device_count} × ${model.device_type}`
    : model.device_type || (model.device_count ? t(`${model.device_count} 台`, String(model.device_count)) : null);
  return <div className="model-summary">
    {model.simulated && <span className="status">{t("模拟", "Simulated")}</span>}
    <dl>
      <div><dt>{t("API 模型 ID", "API model ID")}</dt><dd>{model.served_model_id}</dd></div>
      <div><dt>{t("API 地址", "API URL")}</dt><dd>{model.endpoint}</dd></div>
      {model.precision && <div><dt>{t("精度", "Precision")}</dt><dd>{model.precision}</dd></div>}
      {devices && <div><dt>{t("设备", "Devices")}</dt><dd>{devices}</dd></div>}
    </dl>
  </div>;
}

export function DeleteConfigurationDialog({ name, title, description, onConfirm, onCancel }: {
  name: string; title: string; description: string; onConfirm: () => Promise<void>; onCancel: () => void;
}) {
  const { t } = useLocale();
  const dialogRef = useRef<HTMLDialogElement>(null);
  const titleId = useId();
  const descriptionId = useId();
  const [pending, setPending] = useState(false);
  const [error, setError] = useState("");

  useEffect(() => {
    const dialog = dialogRef.current!;
    dialog.showModal();
    return () => dialog.close();
  }, []);

  async function confirm() {
    setError("");
    setPending(true);
    try {
      await onConfirm();
    } catch (failure) {
      setError(failure instanceof Error ? failure.message : t("删除配置失败，请重试。", "Could not delete the configuration. Try again."));
    } finally {
      setPending(false);
    }
  }

  return <dialog ref={dialogRef} className="confirmation-dialog" aria-labelledby={titleId} aria-describedby={descriptionId}
    onCancel={(event) => { event.preventDefault(); if (!pending) onCancel(); }}>
    <h2 id={titleId}>{title}</h2>
    <p><strong>{name}</strong></p>
    <p id={descriptionId} className="quiet">{description}</p>
    {error && <p className="error" role="alert">{error}</p>}
    <div className="actions">
      <button type="button" className="secondary" autoFocus disabled={pending} onClick={onCancel}>{t("取消", "Cancel")}</button>
      <button type="button" className="danger-button" disabled={pending} onClick={confirm}>
        {pending ? t("删除中", "Deleting") : t("确认删除", "Confirm deletion")}
      </button>
    </div>
  </dialog>;
}

export type ModelEditorMode = "new" | "edit";

export function ModelConfiguration({ deployments, selected, editor, onSelect, onEdit, onSaved, onDeleted }: {
  deployments: Deployment[];
  selected?: Deployment;
  editor?: ModelEditorMode;
  onSelect: (id: string) => void;
  onEdit: (mode?: ModelEditorMode) => void;
  onSaved: (model: Deployment) => void;
  onDeleted: (id: string) => void;
}) {
  const { t } = useLocale();
  const [deleteTarget, setDeleteTarget] = useState<Deployment>();
  const editing = editor === "edit" ? selected : undefined;
  const showEditor = !!editor || !deployments.length;

  return <section className="panel model-configuration">
    <h2>{editing ? t("编辑模型配置", "Edit model configuration") : t("模型配置", "Model configuration")}</h2>
    {showEditor ? <>
      <RequiredHint />
      <ModelConfigForm model={editing} onCancel={deployments.length ? () => onEdit(undefined) : undefined} onSaved={onSaved} />
    </> : <>
      <div className="model-selection-row">
        <label className="field model-picker"><span>{t("本次测试模型", "Model under test")}<RequiredMark /></span>
          <select required value={selected?.id ?? ""} onChange={(event) => onSelect(event.target.value)}>
            <option value="" disabled>{t("选择本次要测试的模型", "Select the model to test")}</option>
            {deployments.map((model) => <option key={model.id} value={model.id}>{model.name}{model.precision && ` · ${model.precision}`}</option>)}
          </select>
        </label>
        <div className="actions">
          <button type="button" className="secondary" onClick={() => onEdit("new")}>{t("新建模型配置", "New model configuration")}</button>
          <button type="button" className="secondary" disabled={!selected} onClick={() => onEdit("edit")}>{t("编辑配置", "Edit configuration")}</button>
          <button type="button" className="secondary danger-button" disabled={!selected} onClick={() => setDeleteTarget(selected)}>
            {t("删除配置", "Delete configuration")}
          </button>
        </div>
      </div>
      {selected && <ModelSummary model={selected} />}
    </>}
    {deleteTarget && <DeleteConfigurationDialog name={deleteTarget.name}
      title={t("删除模型配置？", "Delete model configuration?")}
      description={t("该配置及其已保存的 API Key 将被删除。已有测试报告仍可查看。",
        "This configuration and its saved API key will be deleted. Existing reports remain available.")}
      onCancel={() => setDeleteTarget(undefined)} onConfirm={async () => {
        await api.deleteModel(deleteTarget.id);
        setDeleteTarget(undefined);
        onDeleted(deleteTarget.id);
      }} />}
  </section>;
}

function ModelConfigForm({ model, onSaved, onCancel }: {
  model?: Deployment; onSaved: (deployment: Deployment) => void; onCancel?: () => void;
}) {
  const { t } = useLocale();
  const [pending, setPending] = useState(false);
  const [error, setError] = useState("");
  const [clearKey, setClearKey] = useState(false);
  const [showKey, setShowKey] = useState(false);
  const [keyLength, setKeyLength] = useState(0);
  const keyId = useId();
  const keyHintId = useId();
  const hasKey = !!(model?.has_api_key || model?.api_key_env);

  async function submit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    const form = event.currentTarget;
    const data = new FormData(form);
    const apiKey = clearKey ? null : field(data, "api_key") || undefined;
    if (apiKey && apiKey.length > 8192) {
      setError(t("API Key 最多支持 8,192 个字符，请检查粘贴的内容。", "An API key can have up to 8,192 characters. Check what you pasted."));
      return;
    }
    setError("");
    setPending(true);
    try {
      const input: DeploymentInput = {
        name: field(data, "name"),
        endpoint: field(data, "endpoint"),
        served_model_id: field(data, "served_model_id"),
        model_name: field(data, "model_name") || null,
        model_revision: field(data, "model_revision") || null,
        precision: field(data, "precision") || null,
        runtime: field(data, "runtime") || null,
        device_type: field(data, "device_type") || null,
        device_count: field(data, "device_count") ? Number(field(data, "device_count")) : null,
        tokenizer_revision: field(data, "tokenizer_revision") || null,
        chat_template_sha256: field(data, "chat_template_sha256") || null,
        api_key: apiKey,
        simulated: data.has("simulated"),
        request_usage: data.has("request_usage"),
        thinking_control: field(data, "thinking_control") as DeploymentInput["thinking_control"],
        thinking_budget_parameter: field(data, "thinking_budget_parameter") as DeploymentInput["thinking_budget_parameter"],
        context_window: Number(field(data, "context_window")) || null,
        output_limit: Number(field(data, "output_limit")) || null,
        max_tokens_parameter: field(data, "max_tokens_parameter") as "max_tokens" | "max_completion_tokens",
      };
      onSaved(await (model ? api.updateModel(model.id, input) : api.saveModel(input)));
    } catch (failure) {
      setError(failure instanceof Error ? failure.message : t("请求失败，请重试。", "The request failed. Try again."));
    } finally {
      setPending(false);
    }
  }

  return (
    <form onSubmit={submit}>
      <div className="form-grid deployment-fields">
        <Field label={t("配置名称", "Configuration name")} name="name" initial={model?.name} placeholder={t("示例文本模型 INT4", "Example text model INT4")} />
        <Field label={t("模型 API 地址", "Model API URL")} name="endpoint" initial={model?.endpoint} type="url" placeholder="http://inference.example/v1" />
        <Field label={t("API 模型 ID", "API model ID")} name="served_model_id" initial={model?.served_model_id} placeholder={t("服务实际接受的模型 ID", "Model ID accepted by the endpoint")} />
        <div className="field field-wide model-key-field">
          <label htmlFor={keyId}>API Key<small>{t("选填", "Optional")}</small></label>
          <div className="model-key-input">
            <input id={keyId} name="api_key" type={showKey ? "text" : "password"} autoComplete="new-password"
              autoCapitalize="none" spellCheck={false} aria-describedby={keyHintId} disabled={clearKey}
              placeholder={t("粘贴 API Key", "Paste an API key")} onChange={(event) => setKeyLength(event.target.value.trim().length)} />
            <button type="button" className="secondary" disabled={clearKey || !keyLength} aria-controls={keyId}
              onClick={() => setShowKey(!showKey)}>{showKey ? t("隐藏", "Hide") : t("显示", "Show")}</button>
          </div>
          <p id={keyHintId} className="quiet" role="status">{clearKey
            ? t("保存后将清除现有 API Key。", "Saving will clear the existing API key.")
            : keyLength ? t(`${keyLength} 个字符将写入配置`, `${keyLength} characters will be saved`)
            : hasKey ? t("API Key 已保存。留空保留，填入新 Key 可替换。", "API key saved. Leave blank to keep it or enter a new key to replace it.")
            : t("仅在接口需要鉴权时填写。", "Enter a key if the endpoint requires authentication.")}</p>
          {hasKey && <label className="check">
            <input type="checkbox" checked={clearKey} onChange={(event) => {
              setClearKey(event.target.checked);
              setShowKey(false);
            }} /> {t("清除现有 API Key", "Clear the existing API key")}
          </label>}
        </div>
      </div>
      <h3 className="model-metadata-heading">{t("模型与设备信息", "Model and device details")}</h3>
      <div className="form-grid deployment-fields">
        <Field label={t("基础模型", "Base model")} name="model_name" initial={model?.model_name} placeholder={t("模型家族与规格", "Model family and size")} optional />
        <Field label={t("原始权重版本", "Weights revision")} name="model_revision" initial={model?.model_revision} placeholder={t("提交号或版本标识", "Commit or version")} optional />
        <Field label={t("精度与量化方案", "Precision and quantization")} name="precision" initial={model?.precision} placeholder="BF16 / INT4 AWQ" optional />
        <Field label={t("推理引擎及版本", "Inference engine and version")} name="runtime" initial={model?.runtime} optional />
        <Field label={t("设备型号", "Device type")} name="device_type" initial={model?.device_type} optional />
        <Field label={t("设备数量", "Device count")} name="device_count" initial={model?.device_count} type="number" optional />
        <Field label={t("分词器版本", "Tokenizer revision")} name="tokenizer_revision" initial={model?.tokenizer_revision} optional />
        <Field label={t("聊天模板 SHA-256", "Chat template SHA-256")} name="chat_template_sha256" initial={model?.chat_template_sha256} optional />
      </div>
      <details className="connection-options" onInvalidCapture={e => { e.currentTarget.open = true; }}>
        <summary>{t("接口选项", "API options")}</summary>
        <div className="form-grid advanced-generation">
          <label className="field field-wide"><span>{t("思考控制方式", "Thinking control")}</span>
            <select name="thinking_control" defaultValue={model?.thinking_control ?? "unknown"}>
              <option value="unknown">{t("未知 · 跟随服务", "Unknown · Server default")}</option>
              <option value="template">{t("聊天模板", "Chat template")} · chat_template_kwargs.enable_thinking</option>
              <option value="top_level">{t("顶层字段", "Top level")} · enable_thinking</option>
              <option value="always_on">{t("固定思考", "Always thinking")}</option>
              <option value="always_off">{t("固定直答", "Always direct")}</option>
            </select>
            <small>{t("根据此部署实际支持的参数选择。未知时不发送开关。", "Match the endpoint's supported field. Unknown sends no switch.")}</small>
          </label>
          <label className="field"><span>{t("独立思考预算字段", "Reasoning budget field")}</span>
            <select name="thinking_budget_parameter" defaultValue={model?.thinking_budget_parameter ?? "none"}>
              <option value="none">{t("不发送（默认）", "Omit (default)")}</option>
              <option value="thinking_budget">thinking_budget</option>
              <option value="chat_template_kwargs.thinking_budget">chat_template_kwargs.thinking_budget</option>
            </select>
            <small>{t("仅在服务明确支持时配置。", "Only configure if supported by the endpoint.")}</small>
          </label>
          <Field label={t("上下文窗口 Token", "Context window (tokens)")} name="context_window" type="number" initial={model?.context_window} optional />
          <Field label={t("服务输出上限 Token", "Server output limit (tokens)")} name="output_limit" type="number" initial={model?.output_limit} optional />
        </div>
        <label className="field">
          <span>{t("输出上限字段", "Output limit parameter")}</span>
          <select name="max_tokens_parameter" defaultValue={model?.max_tokens_parameter}>
            <option value="max_tokens">max_tokens</option>
            <option value="max_completion_tokens">max_completion_tokens</option>
          </select>
        </label>
        <label className="check"><input name="request_usage" type="checkbox" defaultChecked={model?.request_usage ?? true} /> {t("请求流式用量", "Request streaming usage")}</label>
        <label className="check"><input name="simulated" type="checkbox" defaultChecked={model?.simulated ?? false} /> {t("模拟模型接口", "Simulated model API")}</label>
      </details>
      {error && <p className="error" role="alert">{error}</p>}
      <div className="actions workflow-actions">
        <button disabled={pending}>{pending ? t("正在保存", "Saving") : model ? t("保存修改", "Save changes") : t("保存模型", "Save model")}</button>
        {onCancel && <button className="secondary" type="button" disabled={pending} onClick={onCancel}>
          {model ? t("取消", "Cancel") : t("选用已保存配置", "Use a saved configuration")}
        </button>}
      </div>
    </form>
  );
}
