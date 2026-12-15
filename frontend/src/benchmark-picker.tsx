import { useEffect, useState } from "react";
import { api, type BenchmarkDetail, type DatasetOption, type DatasetSelection } from "./api";
import { categoryLabel, datasetCategory, datasetKey, datasetLabel } from "./dataset-filters";
import { RequiredMark } from "./forms";
import { useLocale } from "./i18n";

export const selectionKey = (selection: DatasetSelection) =>
  datasetKey({ id: selection.dataset_id, revision: selection.dataset_revision });

function BenchmarkLine({ name, revision, dataset }: { name: string; revision: string; dataset?: DatasetOption }) {
  const { t, language, locale } = useLocale();
  const { summary_zh, summary_en } = dataset?.overview ?? {};
  const description = t(summary_zh ?? summary_en ?? "", summary_en ?? summary_zh ?? "") || (
    dataset ? categoryLabel(datasetCategory(dataset), language) : ""
  );
  const samples = dataset?.case_count;
  const metadata = datasetLabel(revision) + (samples != null ? ` · ${samples.toLocaleString(locale)} ${t("题", "samples")}` : "");
  return <span className="benchmark-line" title={[name, description, metadata].filter(Boolean).join(" · ")}>
    <strong>{name}</strong>
    <span className="quiet benchmark-line-description">{description}</span>
    <small className="quiet benchmark-line-meta">{metadata}</small>
    {dataset?.download_status === "downloaded" && <span className="cache-state cache-downloaded">
      {t("已下载", "Downloaded")}
    </span>}
  </span>;
}

function SubsetPicker({ dataset, selection, onSelect }: {
  dataset: DatasetOption; selection: DatasetSelection; onSelect: (settings: Partial<DatasetSelection>) => void;
}) {
  const { t, locale } = useLocale();
  const [options, setOptions] = useState<BenchmarkDetail["subsets"]>();
  const [failed, setFailed] = useState(false);
  const { id, revision } = dataset;
  const selected = selection.subsets ?? [];
  useEffect(() => {
    let current = true;
    api.datasetDetail({ id, revision }).then(({ subsets }) => {
      if (current) setOptions(subsets);
    }).catch(() => { if (current) setFailed(true); });
    return () => { current = false; };
  }, [id, revision]);

  const unavailable = options ? selected.filter((name) => !options.some((subset) => subset.name === name)) : [];
  return <details className="evaluation-subset-picker">
    <summary>{dataset.title ?? datasetLabel(dataset.id)} <small className="quiet">
      {datasetLabel(revision)} · {selected.length ? t(`已选 ${selected.length} 个子集`, `${selected.length} subsets selected`) : t("全部子集", "All subsets")}
    </small></summary>
    {failed ? <p className="attention">{t("暂时无法读取子集。", "Could not load subsets.")}</p>
      : !options ? <p className="quiet">{t("正在读取子集…", "Loading subsets…")}</p>
      : !options.length ? <p className="quiet">{t("该题库未分子集。", "This benchmark has no separate subsets.")}</p>
      : <div className="subset-options-list">
        {options.map(({ name, sample_count }) => <label className="check" key={name}>
          <input type="checkbox" checked={selected.includes(name)} onChange={(event) => onSelect({
            subsets: event.target.checked ? [...selected, name] : selected.filter((item) => item !== name),
          })} />
          <span>{name}{sample_count != null && <small className="quiet"> · {sample_count.toLocaleString(locale)}</small>}</span>
        </label>)}
      </div>}
    {unavailable.length > 0 && <p className="attention">{t("当前版本缺少子集", "Subsets missing from this revision")} {unavailable.join(", ")}</p>}
    {selected.length > 0 && <button type="button" className="secondary" onClick={() => onSelect({ subsets: [] })}>{t("使用全部子集", "Use all subsets")}</button>}
    <label className="field"><span>{t("此题库样本数上限", "Sample limit for this benchmark")}</span>
      <input type="number" min={1} max={20000} value={selection.sample_limit ?? ""} onChange={(event) =>
        onSelect({ sample_limit: event.target.value ? event.target.valueAsNumber : null })}
        placeholder={t("留空使用全部", "Leave blank for all samples")} />
    </label>
    {selection.sample_limit != null && <label className="check">
      <input type="checkbox" checked={!!selection.stratified} onChange={(event) => onSelect({ stratified: event.target.checked })} />
      {t("按子集比例抽样", "Sample proportionally across subsets")}
    </label>}
  </details>;
}

interface BenchmarkSelectionProps {
  choices: DatasetOption[]; selected: DatasetSelection[]; onChange: (selection: DatasetSelection[]) => void;
}

export function BenchmarkSubsetSettings({ choices, selected, onChange }: BenchmarkSelectionProps) {
  const { t } = useLocale();
  const byKey = new Map(choices.filter((row) => row.managed).map((row) => [datasetKey(row), row]));
  const rows = selected.flatMap((selection) => {
    const key = selectionKey(selection);
    const dataset = byKey.get(key);
    return dataset ? [{ key, selection, dataset }] : [];
  });
  if (!rows.length) return null;

  return <fieldset className="field-wide evaluation-subsets">
    <legend>{t("题库子集与抽样", "Benchmark subsets and sampling")}</legend>
    {rows.map(({ key, selection, dataset }) => <SubsetPicker key={key} dataset={dataset} selection={selection}
      onSelect={(settings) => onChange(selected.map((item) => selectionKey(item) === key ? { ...item, ...settings } : item))} />)}
  </fieldset>;
}

export function BenchmarkPicker({ choices, selected, onChange }: BenchmarkSelectionProps) {
  const { t } = useLocale();
  const [query, setQuery] = useState("");
  const [downloadedOnly, setDownloadedOnly] = useState(false);
  const byKey = new Map(choices.map((row) => [datasetKey(row), row]));
  const selectedKeys = new Set(selected.map(selectionKey));
  const terms = query.trim().toLocaleLowerCase().split(/\s+/).filter(Boolean);
  const matches = choices.filter((row) => {
    if (downloadedOnly && row.download_status !== "downloaded") return false;
    const search = [row.title, row.id, row.revision, ...(row.tags ?? [])].join(" ").toLocaleLowerCase();
    return terms.every((term) => search.includes(term));
  });

  function remove(key: string) {
    onChange(selected.filter((selection) => selectionKey(selection) !== key));
  }

  return <fieldset className="field-wide benchmark-picker">
    <legend>{t("题库选择", "Benchmark selection")}<RequiredMark /></legend>
    <details className="benchmark-menu">
      <summary>{selected.length ? t(`已选择 ${selected.length} 个题库`, `${selected.length} benchmarks selected`) : t("选择题库，可多选", "Select one or more benchmarks")}</summary>
      <div className="benchmark-menu-body">
        <div className="benchmark-picker-filters">
          <input type="search" value={query} aria-label={t("按关键字筛选题库", "Filter benchmarks by keyword")}
            placeholder={t("输入题库名称、标识或版本", "Search by name, ID or revision")}
            onKeyDown={(event) => { if (event.key === "Enter") event.preventDefault(); }}
            onChange={(event) => setQuery(event.target.value)} />
          <label className="check">
            <input type="checkbox" checked={downloadedOnly} onChange={(event) => setDownloadedOnly(event.target.checked)} />
            {t("仅看已下载", "Downloaded only")}
          </label>
        </div>
        <div className="benchmark-options">
          {matches.length === 0 && <p className="quiet">{downloadedOnly
            ? t("没有匹配的已下载题库", "No matching downloaded benchmarks")
            : t("没有匹配的可运行题库", "No matching runnable benchmarks")}</p>}
          {matches.map((row) => {
            const key = datasetKey(row);
            return <label className="check benchmark-option" key={key}>
              <input type="checkbox" checked={selectedKeys.has(key)} onChange={(event) => {
                if (event.target.checked) onChange([...selected, { dataset_id: row.id, dataset_revision: row.revision }]);
                else remove(key);
              }} />
              <BenchmarkLine name={row.title ?? datasetLabel(row.id)} revision={row.revision} dataset={row} />
            </label>;
          })}
        </div>
      </div>
    </details>
    {selected.length > 0 && <ul className="selected-benchmarks">
      {selected.map((selection) => {
        const key = selectionKey(selection);
        const row = byKey.get(key);
        const name = row?.title ?? datasetLabel(selection.dataset_id);
        return <li key={key}>
          <div className="benchmark-selection-header">
            <BenchmarkLine name={name} revision={selection.dataset_revision} dataset={row} />
            <button type="button" className="secondary" aria-label={`${t("移除", "Remove")} ${name} ${datasetLabel(selection.dataset_revision)}`}
              onClick={() => remove(key)}>{t("移除", "Remove")}</button>
          </div>
          {selection.sample_limit != null && <small className="quiet">{t("抽样上限", "Sample limit")} {selection.sample_limit} {t("题", "questions")}
            {selection.stratified && ` · ${t("按子集分层", "Stratified by subset")}`}</small>}
          {!row && <p className="attention">{t("此版本当前不可运行，请移除后重新选择。", "This revision is unavailable. Remove it and select another.")}</p>}
          {row?.sampled && <p className="quiet">{t("此大题库按子集准备样本，最多 20,000 题。", "This large benchmark prepares up to 20,000 samples across subsets.")}</p>}
        </li>;
      })}
    </ul>}
  </fieldset>;
}
