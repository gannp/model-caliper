import type { Run } from "./api";

type Translator = (zh: string, en: string) => string;

const statuses = {
  running: ["执行中", "Running"], completed: ["已完成", "Completed"], partial: ["部分完成", "Partially completed"],
  failed: ["运行失败", "Failed"], interrupted: ["已中断", "Interrupted"],
} as const;
const outcomes: Record<string, readonly [string, string]> = {
  ok: ["完整", "Complete"], truncated: ["截断", "Truncated"], http_error: ["HTTP 错误", "HTTP error"],
  timeout: ["超时", "Timeout"], transport_error: ["连接中断", "Connection lost"], stream_error: ["流内错误", "Stream error"],
  client_limit: ["客户端保护上限", "Client safety limit"],
  protocol_error: ["协议错误", "Protocol error"], incomplete: ["流未完整结束", "Incomplete stream"],
  empty_answer: ["缺少正文", "Empty answer"], unsupported_finish: ["结束原因不支持", "Unsupported finish reason"],
};

export function runStatus(run: Run, t: Translator) {
  const [zh, en] = statuses[run.status];
  return run.status === "running" && run.phase === "loading_dataset"
    ? t("正在准备题库", "Preparing benchmark") : t(zh, en);
}

export function outcomeLabel(key: string, t: Translator) {
  return outcomes[key] ? t(...outcomes[key]) : key;
}

export function performanceColumns(t: Translator) {
  return [t("成功 / 计划", "Success / planned"), t("P95 首输出 ms", "P95 first output ms"),
    t("P95 首正文 ms", "P95 first answer ms"), t("P95 完成 ms", "P95 completion ms"), "P95 TPOT ms",
    t("用量覆盖", "Usage coverage"), t("平均输入 Token", "Mean input tokens"), t("平均输出 Token", "Mean output tokens"),
    t("输出 tok/s", "Output tok/s"), t("请求/秒", "Requests/s"), t("总 tok/s", "Total tok/s"),
    t("平均首输出 ms", "Mean TTFT ms"), t("平均完成 ms", "Mean E2E ms"), t("平均 TPOT ms", "Mean TPOT ms"),
    t("结果", "Outcomes")];
}
