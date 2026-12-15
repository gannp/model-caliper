import type { Deployment, ThinkingMode } from "./api";
import { useLocale } from "./i18n";

export const modeLabels: Record<ThinkingMode, readonly [string, string]> = {
  default: ["跟随服务", "Server default"], on: ["请求开启", "Request on"],
  off: ["请求关闭", "Request off"], legacy_on: ["开启（旧版顶层字段）", "On (legacy top-level field)"],
} as const;

export function supportsMode(deployment: Deployment | undefined, mode: ThinkingMode) {
  const control = deployment?.thinking_control ?? "unknown";
  return mode === "default" || mode === "legacy_on" || ["template", "top_level"].includes(control)
    || control === "always_" + mode;
}

export function ThinkingSelector({ deployment, mode, onChange, blank = false }: {
  deployment?: Deployment; mode: ThinkingMode; onChange: (mode: ThinkingMode) => void; blank?: boolean;
}) {
  const { t } = useLocale();
  const control = deployment?.thinking_control ?? "unknown";
  const hints = {
    unknown: t("如需切换，请在模型配置的接口选项中指定控制方式。", "Set the thinking control under the model’s API options to switch."),
    always_on: t("该服务固定开启思考。", "This service always thinks."),
    always_off: t("该服务固定直答。", "This service always answers directly."),
    top_level: "enable_thinking", template: "chat_template_kwargs.enable_thinking",
  };
  const supported = supportsMode(deployment, mode);
  return <label className="field">
    <span>{t("思考模式", "Thinking mode")}</span>
    <select name="thinking_mode" value={blank && mode === "default" ? "" : mode}
      onChange={event => onChange((event.target.value || "default") as ThinkingMode)}>
      <option value={blank ? "" : "default"}>{t(...modeLabels.default)}</option>
      {(["on", "off", "legacy_on"] as const).map(v => v !== "legacy_on" || mode === v ?
        <option key={v} disabled={!supportsMode(deployment, v)} value={v}>{t(...modeLabels[v])}</option> : null)}
    </select>
    <small className={supported ? "" : "attention"}>{!supported
      ? t("模型与方案不匹配，请更换思考模式或配置接口。", "Select a compatible mode or configure the endpoint.")
      : mode === "legacy_on" ? "enable_thinking = true" : hints[control] +
        ((control === "template" || control === "top_level")
          ? mode === "default" ? t(" · 不发送", " · omitted") : " = " + String(mode === "on") : "")}</small>
  </label>;
}
