import { StrictMode, useEffect, useRef, useState } from "react";
import { createRoot } from "react-dom/client";
import { api, type DatasetHub, type DatasetOption, type Deployment, type IndependentRun, type QualityTest, type TestKind } from "./api";
import { ModelConfiguration, type ModelEditorMode } from "./forms";
import { DatasetPanel } from "./datasets";
import { datasetKey } from "./dataset-filters";
import { TestForm } from "./test-form";
import { TestResults } from "./test-results";
import { PreferencesControls, PreferencesProvider, useLocale } from "./i18n";
import "./styles.css";

type Page = TestKind | "datasets";
const pages: Array<[Page, string, string]> = [
  ["quality", "模型评估", "Model evaluation"], ["performance", "性能测试", "Performance testing"],
  ["datasets", "题库", "Benchmarks"],
];
const datasetHubPreference = "modelcaliper.datasetHub";

function savedDatasetHub(): DatasetHub {
  try {
    if (localStorage.getItem(datasetHubPreference) === "huggingface") return "huggingface";
  } catch { /* The default still works without browser storage. */ }
  return "modelscope";
}

function TestWorkspace({ kind, deployments, datasets, datasetHub, runs, active, initialDataset,
  onModelSaved, onModelDeleted, onStarted }: {
  kind: TestKind;
  deployments: Deployment[];
  datasets: DatasetOption[];
  datasetHub: DatasetHub;
  runs: IndependentRun[];
  active: boolean;
  initialDataset?: string;
  onModelSaved: (model: Deployment) => void;
  onModelDeleted: (id: string) => void;
  onStarted: (run: IndependentRun) => void;
}) {
  const [openRunId, setOpenRunId] = useState<string>();
  const [recordsRevision, setRecordsRevision] = useState(0);
  const [reuse, setReuse] = useState<{ settings: QualityTest; revision: number }>();
  const [modelId, setModelId] = useState(() =>
    kind === "performance" && deployments.length === 1 ? deployments[0].id : "");
  const [modelEditor, setModelEditor] = useState<ModelEditorMode>();
  const configuration = useRef<HTMLDivElement>(null);
  const records = useRef<HTMLDivElement>(null);
  const { t } = useLocale();
  const deployment = deployments.find((model) => model.id === modelId);

  function reveal(section: HTMLDivElement | null) {
    section?.scrollIntoView({ block: "start" });
    section?.focus({ preventScroll: true });
  }

  return <div className="stack">
    <div ref={configuration} className="stack workspace-section" tabIndex={-1}>
      <ModelConfiguration deployments={deployments} selected={deployment} editor={modelEditor} onSelect={setModelId} onEdit={setModelEditor}
        onSaved={(model) => {
          onModelSaved(model);
          setModelId(model.id);
          setModelEditor(undefined);
        }} onDeleted={(id) => {
          onModelDeleted(id);
          setModelId("");
        }} />
      <TestForm key={reuse?.revision} kind={kind} deployment={deployment} deploymentId={deployment?.id} modelEditing={modelEditor !== undefined}
        datasets={datasets} datasetHub={datasetHub} running={active} initialDataset={initialDataset} initialSettings={reuse?.settings}
        onStarted={(run) => {
          onStarted(run);
          setOpenRunId(undefined);
          setRecordsRevision((revision) => revision + 1);
          reveal(records.current);
        }} />
    </div>
    <div id="test-records" ref={records} className="workspace-section" tabIndex={-1}>
      <TestResults key={recordsRevision} runs={runs} openId={openRunId} deployments={deployments} active={active}
        onStarted={run => { onStarted(run); setOpenRunId(run.id); reveal(records.current); }}
        onOpen={(id) => { setOpenRunId(id); reveal(records.current); }} onReuse={(settings) => {
          const suffix = t("（复测）", " (repeat)");
          setReuse((current) => ({ revision: (current?.revision ?? 0) + 1,
            settings: { ...settings, name: settings.name.slice(0, 160 - suffix.length) + suffix } }));
          setModelId(deployments.some((model) => model.id === settings.deployment_id) ? settings.deployment_id : "");
          setModelEditor(undefined);
          reveal(configuration.current);
        }} />
    </div>
  </div>;
}

function UpdateNotice() {
  const { t } = useLocale();
  const [available, setAvailable] = useState(false);

  useEffect(() => {
    const selector = 'script[type="module"][src^="/assets/"]';
    const current = document.querySelector(selector)?.getAttribute("src");
    if (!current || available) return;
    const controller = new AbortController();
    let pending = false;
    async function checkVersion() {
      if (pending || document.hidden) return;
      pending = true;
      try {
        const response = await fetch("/index.html", { cache: "no-store", signal: controller.signal });
        if (!response.ok) return;
        const html = new DOMParser().parseFromString(await response.text(), "text/html");
        const latest = html.querySelector(selector)?.getAttribute("src");
        if (latest && latest !== current) setAvailable(true);
      } catch {
        // A restart may briefly interrupt the check. Keep the current form intact.
      } finally {
        pending = false;
      }
    }
    void checkVersion();
    const timer = window.setInterval(checkVersion, 60_000);
    document.addEventListener("visibilitychange", checkVersion);
    return () => {
      controller.abort();
      window.clearInterval(timer);
      document.removeEventListener("visibilitychange", checkVersion);
    };
  }, [available]);

  if (!available) return null;
  return <p className="cache-notice cache-notice-partial" role="status">
    {t("ModelCaliper 已更新。请在新版中配置测试，当前表单会保留在此标签页。", "ModelCaliper has been updated. Configure tests in the new version. Your edits will stay in this tab.")}{" "}
    <a href="/" target="_blank" rel="noopener">{t("打开新版", "Open new version")}</a>
  </p>;
}

function App() {
  const { t } = useLocale();
  const [page, setPage] = useState<Page>("quality");
  const [deployments, setDeployments] = useState<Deployment[]>([]);
  const [datasets, setDatasets] = useState<DatasetOption[]>([]);
  const [datasetHub, setDatasetHub] = useState<DatasetHub>(savedDatasetHub);
  const [requestedHub, setRequestedHub] = useState<DatasetHub>();
  const [chosenDataset, setChosenDataset] = useState<string>();
  const [runs, setRuns] = useState<IndependentRun[]>([]);
  const [error, setError] = useState("");
  const [loaded, setLoaded] = useState(false);
  const active = runs.some((run) => run.status === "running");
  const updatingCache = datasets.some((row) => row.download_status === "downloading" || row.download_status === "removing");
  const cacheUpdate = useRef(0);

  useEffect(() => {
    let current = true;
    Promise.all([api.deployments(), api.datasets(savedDatasetHub()), api.tests()])
      .then(([endpoints, versions, jobs]) => {
        if (!current) return;
        setDeployments(endpoints);
        setDatasets(versions);
        setRuns(jobs);
        setLoaded(true);
      }).catch(() => {
        if (current) setError("connection");
      });
    return () => { current = false; };
  }, []);

  useEffect(() => {
    if (!active) return;
    let current = true;
    let pending = false;
    const timer = window.setInterval(async () => {
      if (pending) return;
      pending = true;
      try {
        const data = await api.tests();
        if (current) { setRuns(data); setError(""); }
      } catch (failure) {
        if (current) setError(failure instanceof Error ? failure.message : "tasks");
      } finally {
        pending = false;
      }
    }, 800);
    return () => { current = false; window.clearInterval(timer); };
  }, [active]);

  useEffect(() => {
    if (!loaded || (page !== "datasets" && !updatingCache && !active)) return;
    let current = true;
    let pending = false;
    async function refresh() {
      if (pending) return;
      pending = true;
      const version = cacheUpdate.current;
      try {
        const rows = await api.datasets(datasetHub);
        if (current && version === cacheUpdate.current) setDatasets(rows);
      } catch (failure) {
        if (current) setError(failure instanceof Error ? failure.message : "benchmarks");
      } finally {
        pending = false;
      }
    }
    void refresh();
    const timer = updatingCache || active ? window.setInterval(refresh, 1800) : undefined;
    return () => { current = false; window.clearInterval(timer); };
  }, [loaded, page, updatingCache, active, datasetHub]);

  async function changeDatasetHub(hub: DatasetHub) {
    if (hub === datasetHub || requestedHub) return;
    setRequestedHub(hub);
    setError("");
    try {
      const rows = await api.datasets(hub);
      cacheUpdate.current++;
      setDatasets(rows);
      setDatasetHub(hub);
      try { localStorage.setItem(datasetHubPreference, hub); }
      catch { /* The setting still applies until the page is refreshed. */ }
    } catch {
      setError("datasetHub");
    } finally {
      setRequestedHub(undefined);
    }
  }

  const currentPage = pages.find(([key]) => key === page);
  const title = currentPage ? t(currentPage[1], currentPage[2]) : "ModelCaliper";
  const errors: Record<string, string> = {
    connection: t("无法连接 API，请确认本地后端已启动并刷新。", "Could not reach the API. Check that the local backend is running, then refresh."),
    tasks: t("读取任务状态失败", "Could not load task status"),
    benchmarks: t("读取题库状态失败", "Could not load benchmark status"),
    datasetHub: t("题库数据源切换失败，请重试。", "Could not switch the dataset source. Try again."),
  };
  const testPage = page === "quality" || page === "performance";
  return (
    <div className="workspace">
      <aside className="sidebar">
        <div className="brand">
          <div className="brand-logo">
            <img src="/modelcaliper-logo-v2.png" alt="ModelCaliper" width="1254" height="1254" />
          </div>
        </div>
        <nav aria-label={t("工作区", "Workspace")}>
          {pages.map(([key, zh, en]) => <button type="button" key={key}
            className={key === page ? "active" : ""} aria-current={key === page ? "page" : undefined}
            onClick={() => {
              if (page !== key) window.scrollTo(0, 0);
              setPage(key);
            }}>{t(zh, en)}</button>)}
        </nav>
      </aside>
      <main>
        <header className="page-heading">
          <h1>{title}</h1>
          <PreferencesControls />
        </header>
        <UpdateNotice />
        {error && <p className="error" role="alert">{errors[error] ?? error}</p>}
        {!loaded && !error && <p role="status">{t("正在加载工作区", "Loading workspace")}</p>}
        {loaded && testPage &&
          <TestWorkspace key={page} kind={page} deployments={deployments} datasets={datasets} datasetHub={datasetHub} active={active}
            initialDataset={page === "quality" ? chosenDataset : undefined}
            runs={runs.filter((run) => run.test.settings.kind === page)}
            onModelSaved={(model) => setDeployments((current) => current.some((entry) => entry.id === model.id)
              ? current.map((entry) => entry.id === model.id ? model : entry) : [model, ...current])}
            onModelDeleted={(id) => setDeployments((current) => current.filter((model) => model.id !== id))}
            onStarted={(run) => setRuns((current) => [run, ...current])} />}
        {loaded && page === "datasets" &&
          <DatasetPanel datasets={datasets} hub={datasetHub} switchingHub={!!requestedHub}
            onHubChange={changeDatasetHub} onSaved={(dataset) => {
            cacheUpdate.current++;
            setDatasets((current) => [...current, dataset]);
          }} onUpdated={(updated) => {
            cacheUpdate.current++;
            const changes = new Map(updated.map((dataset) => [datasetKey(dataset), dataset]));
            setDatasets((current) => current.map((row) => {
              const changed = changes.get(datasetKey(row));
              return changed ? { ...changed, alternate_revision: row.alternate_revision } : row;
            }));
          }}
            onChoose={(dataset) => { setChosenDataset(datasetKey(dataset)); window.scrollTo(0, 0); setPage("quality"); }} />}
      </main>
    </div>
  );
}

createRoot(document.getElementById("root")!).render(<StrictMode><PreferencesProvider><App /></PreferencesProvider></StrictMode>);
