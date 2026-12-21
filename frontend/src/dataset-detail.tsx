import { useEffect, useId, useRef, useState } from "react";
import Markdown from "react-markdown";
import { api, type BenchmarkDetail, type DatasetOption } from "./api";
import { categoryLabel, datasetCategory, datasetLabel, datasetSource } from "./dataset-filters";
import { useLocale } from "./i18n";

const requirements: Record<string, string> = {
  "需要工具调用与任务环境": "Requires tool calling and a task environment",
  "需要图像、音频、视频或其他专用执行入口": "Requires multimodal input or a specialized runner",
  "需要隔离的代码执行环境": "Requires a code sandbox",
  "HumanEval 需要安装 wasi-python 隔离环境": "Install wasi-python on the server to enable HumanEval",
  "需要多轮推理适配": "Requires multi-turn inference",
  "需要额外配置裁判模型": "Requires a judge model",
  "需要提供数据集或专用数据源": "Requires a dataset or a specialized source",
  "需要额外的指标或聚合适配": "Requires additional scoring or aggregation",
  "目录暂无可核对的样本规模": "Sample count is unavailable in the catalog",
  "需要更长的文本上下文": "Requires a longer text context",
  "需要多轮或非文本消息": "Requires multi-turn or non-text messages",
  "需要专用推理协议或任务执行器": "Requires a specialized protocol or runner",
  "需要官方专项聚合器": "Requires the benchmark's aggregation method",
  "需要专用的数据加载流程": "Requires a specialized data loader",
  "当前环境缺少该适配器或依赖": "Adapter or dependency unavailable",
  "该题库未提供 Hugging Face 数据源": "This benchmark has no Hugging Face source",
  "暂无题库说明": "Benchmark metadata is unavailable",
};

const downloads = {
  local: ["本地题库", "Local dataset"], not_downloaded: ["未下载", "Not downloaded"],
  downloading: ["下载中", "Downloading"], downloaded: ["已下载", "Downloaded"],
  removing: ["移除中", "Removing"],
  failed: ["下载失败", "Download failed"], unavailable: ["需提供数据", "Data required"],
} as const;

export function datasetDownloadLabel(row: DatasetOption, language: string) {
  return downloads[row.download_status ?? "local"][language === "en" ? 1 : 0];
}

export function datasetCondition(row: DatasetOption, language: string) {
  if (row.runnable !== false) {
    if (row.sampled) return language === "en" ? "Sampling available" : "可抽样评测";
    return language === "en" ? "Ready to evaluate" : "可在平台评测";
  }
  const reason = row.unavailable_reason ?? "";
  if (reason.startsWith("需要安装 ")) return language === "zh" ? "需要安装评测组件" : "Requires the evaluation component";
  if (language === "zh") return reason || "待接入评测";
  return requirements[reason] ?? "Evaluation support pending";
}

export function BenchmarkTags({ row, compact = false }: { row: DatasetOption; compact?: boolean }) {
  const { language, t } = useLocale();
  const overview = row.overview;
  if (!overview) return null;
  const tags = compact ? overview.tags.slice(0, 3) : overview.tags;
  const metrics = compact
    ? [overview.primary_metric ?? overview.metrics[0]].filter(Boolean)
    : [...new Set([overview.primary_metric, ...overview.metrics].filter(Boolean))];
  const total = overview.tags.length + new Set([overview.primary_metric, ...overview.metrics].filter(Boolean)).size;
  if (!total) return null;
  return <span className="benchmark-tags" aria-label={t("能力标签和指标", "Capability tags and metrics")}>
    {tags.map((tag) => <span className="benchmark-chip" key={tag} title={tag}>
      {language === "zh" ? overview.tag_labels[tag] ?? tag : tag}
    </span>)}
    {metrics.map((metric) => <span className="benchmark-chip metric-chip" key={`metric-${metric}`}>{metric}</span>)}
    {compact && total > tags.length + metrics.length &&
      <span className="benchmark-chip count-chip">+{total - tags.length - metrics.length}</span>}
  </span>;
}

const link = (url?: string | null) => url && /^https?:\/\//i.test(url) ? url : undefined;

export function DatasetDetail({ row, onClose }: { row: DatasetOption; onClose: () => void }) {
  const { t, language, locale } = useLocale();
  const [detail, setDetail] = useState<BenchmarkDetail>();
  const [failed, setFailed] = useState(false);
  const dialog = useRef<HTMLDialogElement>(null);
  const titleId = useId();
  const { id, revision, overview } = row;
  const number = (value: number | null | undefined) => value?.toLocaleString(locale, { maximumFractionDigits: 1 }) ?? "—";

  useEffect(() => {
    const element = dialog.current!;
    element.showModal();
    return () => element.close();
  }, []);

  useEffect(() => {
    let current = true;
    api.datasetDetail({ id, revision }).then((data) => { if (current) setDetail(data); })
      .catch(() => { if (current) setFailed(true); });
    return () => { current = false; };
  }, [id, revision]);

  const showChinese = detail?.description_zh && (language === "zh" || !detail.description_en);
  const description = showChinese ? detail?.description_zh : detail?.description_en;
  const descriptionLanguage = showChinese ? "zh-CN" : "en";
  const official = row.benchmark && overview
    ? `https://evalscope.readthedocs.io/${locale.toLowerCase()}/latest/benchmarks/${encodeURIComponent(row.benchmark)}.html`
    : undefined;
  const facts = [
    [t("评测条件", "Evaluation requirements"), datasetCondition(row, language)],
    [t("下载状态", "Download status"), datasetDownloadLabel(row, language)],
    [t("数据源", "Data source"), link(row.source)
      ? <a href={link(row.source)} target="_blank" rel="noreferrer">{datasetSource(row, language)}</a> : datasetSource(row, language)],
    [t("题库版本", "Dataset revision"), <code>{row.managed ? datasetLabel(revision) : revision}</code>],
    [t("主要指标", "Primary metric"), overview?.primary_metric],
    [t("数据划分", "Evaluation split"), detail?.evaluation_split],
    [t("聚合方式", "Aggregation"), detail?.aggregation],
    [t("提示词长度 · 平均 / 最大字符", "Prompt length · mean / max characters"),
      detail?.prompt_length_mean != null || detail?.prompt_length_max != null
        ? `${number(detail?.prompt_length_mean)} / ${number(detail?.prompt_length_max)}` : null],
  ];

  return <dialog ref={dialog} className="dataset-drawer" aria-labelledby={titleId}
    onClick={(event) => { if (event.target === event.currentTarget) onClose(); }}
    onCancel={(event) => { event.preventDefault(); onClose(); }}>
    <div className="dataset-drawer-content">
      <header className="dataset-drawer-header">
        <div>
          <div className="benchmark-name">
            <h2 id={titleId}>{row.title ?? row.id}</h2>
            {overview?.modality && <span className="benchmark-chip modality-chip">{overview.modality.toUpperCase()}</span>}
          </div>
          <p className="benchmark-code">{row.benchmark ?? row.id} · {categoryLabel(datasetCategory(row), language)}</p>
        </div>
        <button className="drawer-close" type="button" aria-label={t("关闭详情", "Close details")} onClick={onClose}>×</button>
      </header>
      <div className="dataset-drawer-body">
        <div className="benchmark-facts">
          <div><span>{t("样本数", "Samples")}</span><strong>{number(row.case_count)}</strong></div>
          {overview?.subset_count != null && <div><span>{t("子集", "Subsets")}</span><strong>{number(overview.subset_count)}</strong></div>}
          {overview?.few_shot != null && <div><span>{t("默认示例", "Default shots")}</span><strong>{overview.few_shot}-shot</strong></div>}
        </div>
        <BenchmarkTags row={row} />
        <section className="dataset-description">
          {description ? <div lang={descriptionLanguage} className="benchmark-markdown"><Markdown skipHtml components={{
            img: () => null,
            a: ({ href, children }) => link(href) ? <a href={href} target="_blank" rel="noreferrer">{children}</a> : <span>{children}</span>,
          }}>{description}</Markdown></div> : <p className="quiet" role={failed ? "alert" : "status"}>
            {failed ? t("无法读取题库介绍。", "Could not load the benchmark description.")
              : !detail ? t("正在读取题库详情", "Loading benchmark details")
              : row.managed ? t("暂无这项题库的介绍。", "No description is available for this benchmark.")
              : t("此题库来自本地，可以在模型评估中选用。", "This is a local dataset available in model evaluation.")}
          </p>}
        </section>
        <h3>{t("评测配置", "Benchmark configuration")}</h3>
        <dl className="benchmark-metadata">
          {facts.filter(([, value]) => value != null && value !== "").map(([label, value]) =>
            <div key={String(label)}><dt>{label}</dt><dd>{value}</dd></div>)}
        </dl>
        {!!detail?.subsets.length && <details className="connection-options">
          <summary>{t("查看子集", "View subsets")} · {number(detail.subsets.length)}</summary>
          <ul className="benchmark-subsets">{detail.subsets.map((subset) => <li key={subset.name}>
            <code>{subset.name}</code><span>{number(subset.sample_count)}</span>
          </li>)}</ul>
        </details>}
        {(row.benchmark || link(detail?.paper_url)) && <div className="benchmark-links">
          {row.benchmark && <a href={"/api/v1/datasets/official-task?" + new URLSearchParams({ id, revision })}>
            {t("下载原生评测配置", "Download native evaluation config")}
          </a>}
          {official && <a href={official} rel="noreferrer" target="_blank">{t("题库文档", "Benchmark documentation")} ↗</a>}
          {link(detail?.paper_url) && <a href={link(detail?.paper_url)} target="_blank" rel="noreferrer">{t("论文", "Paper")} ↗</a>}
        </div>}
      </div>
    </div>
  </dialog>;
}
