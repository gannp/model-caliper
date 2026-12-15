import { useEffect, useId, useRef, useState, type FormEvent } from "react";
import { api, type DatasetCacheBatchRemoval, type DatasetHub, type DatasetOption } from "./api";
import { BenchmarkTags, DatasetDetail, datasetCondition, datasetDownloadLabel } from "./dataset-detail";
import { DatasetFilters, categoryLabel, datasetCategory, datasetKey, datasetLabel, useDatasetFilters } from "./dataset-filters";
import { useLocale } from "./i18n";

const PAGE_SIZES = [10, 20, 50, 100];

function formatBytes(bytes: number, locale: string) {
  const units = ["B", "KiB", "MiB", "GiB", "TiB"];
  let unit = 0;
  while (bytes >= 1024 && unit < units.length - 1) {
    bytes /= 1024;
    unit++;
  }
  return `${bytes.toLocaleString(locale, { maximumFractionDigits: 1 })} ${units[unit]}`;
}

function RemoveCacheDialog({ rows, pending, error, onCancel, onConfirm }: {
  rows: DatasetOption[];
  pending: boolean;
  error: string;
  onCancel: () => void;
  onConfirm: () => void;
}) {
  const { t, locale } = useLocale();
  const modal = useRef<HTMLDialogElement>(null);
  const title = useId();
  const note = useId();
  const row = rows[0];
  useEffect(() => {
    const dialog = modal.current!;
    dialog.showModal();
    return () => dialog.close();
  }, []);
  return <dialog ref={modal} className="confirmation-dialog" aria-labelledby={title} aria-describedby={note}
    onCancel={(event) => { event.preventDefault(); if (!pending) onCancel(); }}>
    <h2 id={title}>{t("移除题库缓存？", "Remove benchmark cache?")}</h2>
    {rows.length === 1 ? <p><strong>{row.title ?? row.id}</strong>
      {row.cache_size_bytes != null && ` · ${formatBytes(row.cache_size_bytes, locale)}`}</p>
      : <><p><strong>{t(`已选 ${rows.length} 项`, `${rows.length} selected`)}</strong></p>
        <ul className="cache-selection-list">{rows.slice(0, 6).map((item) =>
          <li key={datasetKey(item)}>{item.title ?? item.id}</li>)}
          {rows.length > 6 && <li>{t(`另有 ${rows.length - 6} 项`, `${rows.length - 6} more`)}</li>}
        </ul></>}
    <p id={note} className="quiet">{t("下次评测时会按需重新准备题库。已有报告和其他题库共用的缓存会保留。",
      "The benchmark will be prepared on demand next time. Existing reports and files shared with other benchmarks are kept.")}</p>
    {error && <p className="error" role="alert">{error}</p>}
    <div className="actions">
      <button type="button" className="secondary" disabled={pending} autoFocus onClick={onCancel}>{t("取消", "Cancel")}</button>
      <button type="button" className="danger-button" disabled={pending} onClick={onConfirm}>
        {pending ? t("移除中", "Removing") : t("确认移除", "Confirm removal")}
      </button>
    </div>
  </dialog>;
}

export function DatasetPanel({ datasets, hub, switchingHub, onHubChange, onSaved, onChoose, onUpdated }: {
  datasets: DatasetOption[];
  hub: DatasetHub;
  switchingHub: boolean;
  onHubChange: (hub: DatasetHub) => Promise<void>;
  onSaved: (dataset: DatasetOption) => void;
  onChoose: (dataset: DatasetOption) => void;
  onUpdated: (datasets: DatasetOption[]) => void;
}) {
  const { t, language, locale } = useLocale();
  const sourceHintId = useId();
  const formatHintId = useId();
  const [detailKey, setDetailKey] = useState<string>();
  const [pending, setPending] = useState(false);
  const [error, setError] = useState("");
  const [availability, setAvailability] = useState("all");
  const [downloadFilter, setDownloadFilter] = useState("all");
  const [downloads, setDownloads] = useState<string[]>([]);
  const [downloadError, setDownloadError] = useState("");
  const [selectedKeys, setSelectedKeys] = useState<Set<string>>(new Set());
  const [removeTarget, setRemoveTarget] = useState<{ rows: DatasetOption[]; bulk: boolean }>();
  const [removing, setRemoving] = useState(false);
  const [removeError, setRemoveError] = useState("");
  const [removal, setRemoval] = useState<DatasetCacheBatchRemoval>();
  const [usedBytes, setUsedBytes] = useState<number>();
  const [page, setPage] = useState(0);
  const [pageSize, setPageSize] = useState(20);
  const filters = useDatasetFilters(datasets);
  const matches = filters.matches.filter((row) => {
    if (downloadFilter === "downloaded" && row.download_status !== "downloaded" && row.download_status !== "removing") return false;
    if (downloadFilter === "other" && (!row.managed || row.download_status === "downloaded")) return false;
    if (availability === "runnable") return row.runnable !== false;
    if (availability === "other") return row.runnable === false;
    return true;
  });
  const visiblePage = Math.min(page, Math.max(0, Math.ceil(matches.length / pageSize) - 1));
  const start = visiblePage * pageSize;
  const end = Math.min(start + pageSize, matches.length);
  const official = datasets.filter((row) => row.managed);
  const runnable = official.filter((row) => row.runnable !== false);
  const downloaded = official.filter((row) => row.download_status === "downloaded");
  const detailRow = datasets.find((row) => datasetKey(row) === detailKey);
  const bulkView = downloadFilter === "downloaded";
  const selectable = bulkView ? matches.filter((row) => row.removable && row.download_status === "downloaded") : [];
  const selected = selectable.filter((row) => selectedKeys.has(datasetKey(row)));
  const allSelected = selectable.length > 0 && selected.length === selectable.length;

  useEffect(() => {
    let current = true;
    api.datasetCacheUsage().then(({ used_bytes }) => { if (current) setUsedBytes(used_bytes); })
      .catch(() => { if (current) setUsedBytes(undefined); });
    return () => { current = false; };
  }, [datasets]);

  function resetSelection() {
    setPage(0);
    setSelectedKeys(new Set());
  }

  function toggleSelection(row: DatasetOption) {
    const key = datasetKey(row);
    setSelectedKeys((current) => {
      const next = new Set(current);
      if (next.has(key)) next.delete(key);
      else next.add(key);
      return next;
    });
  }

  function confirmRemoval(rows: DatasetOption[], bulk: boolean) {
    setRemoveError("");
    setRemoval(undefined);
    setRemoveTarget({ rows, bulk });
  }

  const cacheMessage = (failure: unknown, fallback: string) => {
    if (!(failure instanceof Error)) return fallback;
    if (failure.message === "dataset_cache_busy") return t("题库缓存正在使用，请等评测或下载结束后重试。",
      "The cache is in use. Try again after the evaluation or download finishes.");
    if (failure.message === "dataset_cache_remove_failed") return t("部分缓存文件暂时无法移除，请检查文件是否被占用后重试。",
      "Some cache files could not be removed. Check whether they are in use, then retry.");
    if (failure.message === "dataset_cache_not_found") return t("找不到该题库版本。", "This benchmark revision was not found.");
    return failure.message;
  };

  async function download(dataset: DatasetOption) {
    const key = datasetKey(dataset);
    setDownloadError("");
    setDownloads((current) => [...current, key]);
    try {
      onUpdated([await api.downloadDataset(dataset)]);
    } catch (failure) {
      setDownloadError(cacheMessage(failure, t("无法启动题库下载", "Could not start the download")));
    } finally {
      setDownloads((current) => current.filter((value) => value !== key));
    }
  }

  async function remove() {
    if (!removeTarget || removing) return;
    setRemoveError("");
    setRemoving(true);
    try {
      let result: DatasetCacheBatchRemoval;
      if (removeTarget.bulk) {
        result = await api.removeDatasetCaches(removeTarget.rows);
      } else {
        const item = await api.removeDatasetCache(removeTarget.rows[0]);
        result = item.already_absent
          ? { removed: [], already_absent: [item.dataset], skipped: [] }
          : { removed: [item], already_absent: [], skipped: [] };
      }
      const updated = [...result.removed.map(({ dataset }) => dataset), ...result.already_absent];
      onUpdated(updated);
      setSelectedKeys((current) => {
        const next = new Set(current);
        for (const dataset of updated) next.delete(datasetKey(dataset));
        return next;
      });
      setRemoval(result);
      setRemoveTarget(undefined);
    } catch (failure) {
      setRemoveError(cacheMessage(failure, t("无法移除题库缓存", "Could not remove the benchmark cache")));
    } finally {
      setRemoving(false);
    }
  }

  async function submit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    const form = event.currentTarget;
    const file = new FormData(form).get("dataset");
    if (!(file instanceof File) || !file.size || file.size > 5_000_000) {
      setError(t("请选择不超过 5 MB 的题库 JSON 文件。", "Select a JSON dataset file up to 5 MB."));
      return;
    }
    setPending(true);
    setError("");
    try {
      const dataset = await api.importDataset(JSON.parse(await file.text()));
      form.reset();
      onSaved(dataset);
    } catch (failure) {
      setError(failure instanceof SyntaxError ? t("请检查题库文件是否为有效 JSON。", "Check that the file is valid JSON.")
        : failure instanceof Error ? failure.message : t("导入失败", "Import failed"));
    } finally {
      setPending(false);
    }
  }

  return (
    <div className="stack">
      <details className="panel catalog-settings">
        <summary>{t("题库设置", "Benchmark settings")}</summary>
        <div className="catalog-settings-content">
          <div>
            <label className="field">
              <span className="catalog-setting-title">{t("题库数据源", "Dataset source")}</span>
              <select value={hub} aria-describedby={sourceHintId} disabled={switchingHub || pending}
                onChange={(event) => void onHubChange(event.target.value === "huggingface" ? "huggingface" : "modelscope")}>
                <option value="modelscope">ModelScope</option>
                <option value="huggingface">Hugging Face</option>
              </select>
            </label>
            <p id={sourceHintId} className="quiet catalog-setting-hint">{switchingHub ? t("正在切换数据源…", "Switching dataset source…")
              : t("下载与评测使用所选来源。部分题库只支持一个来源。", "Downloads and evaluations use this source. Some benchmarks support only one source.")}</p>
          </div>
          <form onSubmit={submit}>
            <h3 className="catalog-setting-title">{t("自定义题库", "Custom datasets")}</h3>
            <div className="actions catalog-import-controls">
              <div className="field">
                <input type="file" name="dataset" aria-label={t("题库 JSON", "Dataset JSON")} aria-describedby={formatHintId}
                  accept=".json,application/json" required />
              </div>
              <button type="submit" disabled={pending || switchingHub}>{pending ? t("正在导入", "Importing") : t("导入题库", "Import dataset")}</button>
            </div>
            <p id={formatHintId} className="quiet catalog-setting-hint">{t("JSON 包含 id、revision 和 cases。每题提供 id、prompt、expected，评分器可选 exact 或 json。",
              "JSON must contain id, revision and cases. Each case needs id, prompt and expected, with optional exact or json scoring.")}</p>
            {error && <p className="error" role="alert">{error}</p>}
          </form>
        </div>
      </details>
      <section className="panel catalog-panel">
        <div className="section-bar catalog-heading">
          <dl className="catalog-totals">
            <div><dt>{t("目录条目", "In catalog")}</dt><dd>{official.length.toLocaleString(locale)}</dd></div>
            <div><dt>{t("可评测", "Runnable")}</dt><dd>{runnable.length.toLocaleString(locale)}</dd></div>
            <div><dt>{t("已下载", "Downloaded")}</dt><dd>{downloaded.length.toLocaleString(locale)}</dd></div>
            <div><dt>{t("缓存总占用", "Total cache size")}</dt>
              <dd>{usedBytes === undefined ? "—" : formatBytes(usedBytes, locale)}</dd></div>
          </dl>
        </div>
        <div className="form-grid catalog-filters">
          <DatasetFilters filters={filters} onChange={resetSelection} />
          <label className="field"><span>{t("评测能力", "Evaluation")}</span>
            <select value={availability} onChange={(event) => { setAvailability(event.target.value); resetSelection(); }}>
              <option value="all">{t("全部题库", "All benchmarks")}</option>
              <option value="runnable">{t("可直接运行", "Runnable")}</option>
              <option value="other">{t("待接入评测", "Support pending")}</option>
            </select>
          </label>
          <label className="field"><span>{t("下载状态", "Download status")}</span>
            <select value={downloadFilter} onChange={(event) => { setDownloadFilter(event.target.value); resetSelection(); }}>
              <option value="all">{t("全部状态", "All statuses")}</option>
              <option value="downloaded">{t("已下载", "Downloaded")}</option>
              <option value="other">{t("尚未下载完成", "Not fully downloaded")}</option>
            </select>
          </label>
        </div>
        {bulkView && <div className="actions cache-batch">
          <button type="button" className="secondary" disabled={!selectable.length}
            onClick={() => setSelectedKeys(new Set(allSelected ? [] : selectable.map(datasetKey)))}>
            {allSelected ? t("取消全选", "Deselect all") : t("全选筛选结果", "Select all matches")}
          </button>
          <span className="quiet" aria-live="polite">{t(`已选 ${selected.length} 项`, `${selected.length} selected`)}</span>
          <button type="button" className="danger-button" aria-haspopup="dialog" disabled={!selected.length}
            onClick={() => confirmRemoval(selected, true)}>{t("批量移除", "Remove selected")}</button>
        </div>}
        {downloadError && <p className="error" role="alert">{downloadError}</p>}
        {removal && <div className={"cache-notice" + (removal.skipped.length ? " cache-notice-partial" : "")} role="status">
          <p>{t(`已移除 ${removal.removed.length} 项`, `${removal.removed.length} removed`)} · {formatBytes(
            removal.removed.reduce((sum, item) => sum + item.removed_bytes, 0), locale)}</p>
          {!!removal.already_absent.length && <p>{t(`缓存已不存在 ${removal.already_absent.length} 项`,
            `${removal.already_absent.length} already absent`)}</p>}
          {removal.removed.length === 1 && removal.removed[0].shared_bytes > 0 && <p>{t("保留共用缓存", "Shared cache kept")} ·
            {" "}{formatBytes(removal.removed[0].shared_bytes, locale)}</p>}
          {!!removal.skipped.length && <details>
            <summary>{t(`未移除 ${removal.skipped.length} 项`, `${removal.skipped.length} skipped`)}</summary>
            <ul className="cache-selection-list">{removal.skipped.map((item) =>
              <li key={datasetKey(item)}>{datasets.find((row) => datasetKey(row) === datasetKey(item))?.title ?? datasetLabel(item.id)}
                {" · "}{cacheMessage(new Error(item.reason), "")}</li>)}</ul>
          </details>}
        </div>}
        {matches.length ? <div className="table-scroll catalog-table-frame"><table className="catalog-table">
          <thead><tr>{bulkView && <th scope="col" className="catalog-select">{t("选择", "Select")}</th>}
            <th scope="col">{t("题库", "Benchmark")}</th><th scope="col">{t("类别", "Category")}</th>
            <th scope="col">{t("题量", "Samples")}</th><th scope="col">{t("评测条件", "Evaluation requirements")}</th>
            <th scope="col">{t("下载状态", "Download status")}</th>
            <th scope="col">{t("操作", "Actions")}</th></tr></thead>
          <tbody>{matches.slice(start, end).map((row) =>
            <tr key={datasetKey(row)} onClick={(event) => {
              if (!(event.target as Element).closest("button, a, .catalog-select")) setDetailKey(datasetKey(row));
            }}>
              {bulkView && <td className="catalog-select"><input type="checkbox"
                aria-label={t("选择", "Select") + " " + (row.title ?? row.id)}
                checked={row.removable === true && selectedKeys.has(datasetKey(row))}
                disabled={!row.removable || row.download_status !== "downloaded"} onChange={() => toggleSelection(row)} /></td>}
              <th scope="row">
                <span className="benchmark-name">
                  <button className="text-button benchmark-title" type="button" aria-haspopup="dialog"
                    onClick={() => setDetailKey(datasetKey(row))}>{row.title ?? row.id}</button>
                  {row.overview?.modality && <span className="benchmark-chip modality-chip">{row.overview.modality.toUpperCase()}</span>}
                </span>
                <small className="benchmark-code">{row.benchmark ?? row.id}{!row.managed && ` · ${row.revision}`}</small>
                <BenchmarkTags row={row} compact />
              </th>
              <td>{categoryLabel(datasetCategory(row), language)}</td>
              <td className="benchmark-count">{row.case_count?.toLocaleString(locale) ?? "—"}</td>
              <td className={row.runnable === false ? "benchmark-requirement" : "benchmark-ready"}>{datasetCondition(row, language)}</td>
              <td>
                <span className={"cache-state cache-" + (row.download_status ?? "local")}>{datasetDownloadLabel(row, language)}</span>
                {row.cache_size_bytes != null && <small className="quiet">{formatBytes(row.cache_size_bytes, locale)}</small>}
                {row.cache_kind === "snapshot" && <small>{t("已缓存源文件", "Source files cached")}</small>}
                {row.download_error && <small className="attention">{t(row.download_error, "Check the source, access and disk space, then retry.")}</small>}
              </td>
              <td><div className="actions">
                {row.downloadable && row.download_status !== "downloaded" && row.download_status !== "removing" &&
                  <button type="button" className="text-button"
                    disabled={row.download_status === "downloading" || downloads.includes(datasetKey(row))}
                    aria-label={t("下载", "Download") + " " + (row.title ?? row.id)} onClick={() => download(row)}>
                    {row.download_status === "downloading" || downloads.includes(datasetKey(row)) ? t("下载中", "Downloading")
                      : row.download_status === "failed" ? t("重试下载", "Retry") : t("下载", "Download")}
                  </button>}
                {row.removable && <button type="button" className="text-button cache-remove" aria-haspopup="dialog"
                  aria-label={t("移除", "Remove") + " " + (row.title ?? row.id)}
                  onClick={() => confirmRemoval([row], false)}>
                  {t("移除", "Remove")}
                </button>}
                {row.runnable !== false && <button type="button" className="text-button"
                  aria-label={t("选用", "Use") + " " + (row.title ?? row.id)} onClick={() => onChoose(row)}>{t("选用", "Use")}</button>}
                {row.runnable === false && <button type="button" className="text-button" aria-haspopup="dialog"
                  aria-label={t("详情", "Details") + " " + (row.title ?? row.id)}
                  onClick={() => setDetailKey(datasetKey(row))}>{t("详情", "Details")}</button>}
              </div></td>
            </tr>)}</tbody>
        </table></div> : <p className="quiet">{t("没有匹配的题库。", "No matching benchmarks.")}</p>}
        {matches.length > 0 && <div className="actions answer-pages catalog-pagination" role="group" aria-label={t("题库目录分页", "Benchmark pages")}>
          <label className="field catalog-page-size">
            <span>{t("每页条数", "Items per page")}</span>
            <select value={pageSize} onChange={(event) => { setPageSize(Number(event.target.value)); setPage(0); }}>
              {PAGE_SIZES.map((size) => <option value={size} key={size}>{size}</option>)}
            </select>
          </label>
          <button type="button" className="secondary" disabled={!visiblePage} onClick={() => setPage(visiblePage - 1)}>{t("上一页", "Previous")}</button>
          <span className="quiet" aria-live="polite">{start + 1}–{end} / {matches.length}</span>
          <button type="button" className="secondary" disabled={end === matches.length}
            onClick={() => setPage(visiblePage + 1)}>{t("下一页", "Next")}</button>
        </div>}
      </section>
      {detailRow && <DatasetDetail key={detailKey} row={detailRow} onClose={() => setDetailKey(undefined)} />}
      {removeTarget && <RemoveCacheDialog rows={removeTarget.rows} pending={removing} error={removeError}
        onCancel={() => setRemoveTarget(undefined)} onConfirm={remove} />}
    </div>
  );
}
