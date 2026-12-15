export type Purpose = "quantization" | "devices" | "deployment";
export type DatasetHub = "modelscope" | "huggingface";

export type ThinkingMode = "default" | "on" | "off" | "legacy_on";
export type ThinkingControl = "unknown" | "template" | "top_level" | "always_on" | "always_off";

export interface DeploymentInput {
  thinking_control?: ThinkingControl;
  thinking_budget_parameter?: "none" | "thinking_budget" | "chat_template_kwargs.thinking_budget";
  context_window?: number | null;
  output_limit?: number | null;
  name: string;
  endpoint: string;
  served_model_id: string;
  model_name?: string | null;
  model_revision?: string | null;
  precision?: string | null;
  runtime?: string | null;
  device_type?: string | null;
  device_count?: number | null;
  tokenizer_revision?: string | null;
  chat_template_sha256?: string | null;
  api_key?: string | null;
  simulated?: boolean;
  request_usage?: boolean;
  max_tokens_parameter?: "max_tokens" | "max_completion_tokens";
}

export interface Deployment extends Omit<DeploymentInput, "api_key"> {
  id: string;
  created_at: string;
  api_key_env?: string | null;
  has_api_key?: boolean;
}

export interface ExperimentInput {
  name: string;
  purpose: Purpose;
  baseline_id: string;
  candidate_id: string;
  dataset_id: string;
  dataset_revision: string;
}

export interface Experiment extends Omit<ExperimentInput, "baseline_id" | "candidate_id"> {
  id: string;
  created_at: string;
  status: "planned";
  baseline: Deployment;
  candidate: Deployment;
  workloads: Array<{
    name: string;
    target_input_tokens: number;
    max_output_tokens: number;
    concurrency: number[];
    requests_per_level: number;
  }>;
  comparison: {
    status: "aligned_on_declared_fields" | "review_required" | "deployment_only";
    differences: Array<{
      field: string;
      baseline: string | number | null;
      candidate: string | number | null;
      expected: boolean;
    }>;
    missing_fields: string[];
    expected_change_observed: boolean;
  };
}

async function request<T>(path: string, body?: object, method?: "DELETE" | "PUT"): Promise<T> {
  const response = await fetch("/api/v1/" + path, body === undefined ? { method } : {
    method: method ?? "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
  if (!response.ok) {
    const error = await response.json().catch(() => null);
    const detail = error?.detail;
    if (typeof detail === "string") throw new Error(detail);
    if (Array.isArray(detail) && typeof detail[0]?.msg === "string") throw new Error(detail[0].msg);
    throw new Error("HTTP " + response.status);
  }
  return response.status === 204 ? undefined as T : response.json() as Promise<T>;
}

export const api = {
  testPlans: (kind: TestKind, hub: DatasetHub) => request<SavedTestPlan[]>("test-plans?" + new URLSearchParams({ kind, hub })),
  saveTestPlan: (settings: TestPlanInput) => request<SavedTestPlan>("test-plans", settings),
  deleteTestPlan: (id: string) => request<void>("test-plans/" + id, undefined, "DELETE"),
  rescore: (id: string) => request<IndependentRun>("tests/" + id + "/rescore", {}),
  verifyThinking: (id: string) => request<IndependentRun>("deployments/" + id + "/thinking-check", {}),
  pilot: (id: string, deployment_id: string, max_output_tokens: number, thinking_mode: ThinkingMode, selection: "sample" | "capped") =>
    request<IndependentRun>("tests/" + id + "/pilot", { deployment_id, max_output_tokens, thinking_mode, selection }),
  tests: () => request<IndependentRun[]>("tests"),
  startTest: (test: TestInput) => request<IndependentRun>("tests", test),
  testReport: (id: string) => request<TestReport>("tests/" + id + "/report"),
  compareTests: (left: string, right: string) =>
    request<TestComparison>("tests/compare?" + new URLSearchParams({ left, right })),
  datasets: (hub: DatasetHub) => request<DatasetOption[]>("datasets?" + new URLSearchParams({ hub })),
  datasetDetail: (dataset: Pick<DatasetOption, "id" | "revision">) =>
    request<BenchmarkDetail>("datasets/detail?" + new URLSearchParams({ id: dataset.id, revision: dataset.revision })),
  importDataset: (payload: object) => request<DatasetOption>("datasets", payload),
  downloadDataset: (dataset: DatasetOption) =>
    request<DatasetOption>("datasets/download", { id: dataset.id, revision: dataset.revision }),
  datasetCacheUsage: () => request<{ used_bytes: number }>("datasets/cache"),
  removeDatasetCache: (dataset: DatasetOption) => request<DatasetCacheRemoval>(
    "datasets/cache?" + new URLSearchParams({ id: dataset.id, revision: dataset.revision }), undefined, "DELETE"),
  removeDatasetCaches: (datasets: DatasetOption[]) => request<DatasetCacheBatchRemoval>("datasets/cache/remove", {
    datasets: datasets.map(({ id, revision }) => ({ id, revision })),
  }),
  runs: (experimentId: string) => request<Run[]>("experiments/" + experimentId + "/runs"),
  run: (experimentId: string, mode: Run["mode"]) =>
    request<Run>("experiments/" + experimentId + "/runs", { mode }),
  report: (id: string) => request<EvaluationReport>("runs/" + id + "/report"),
  deployments: () => request<Deployment[]>("deployments"),
  experiments: () => request<Experiment[]>("experiments"),
  saveModel: (input: DeploymentInput) => request<Deployment>("deployments", input),
  updateModel: (id: string, input: DeploymentInput) => request<Deployment>("deployments/" + id, input, "PUT"),
  deleteModel: (id: string) => request<void>("deployments/" + id, undefined, "DELETE"),
  plan: (input: ExperimentInput) => request<Experiment>("experiments", input),
};

export interface DatasetRef {
  id: string;
  revision: string;
  sha256: string;
  case_count: number;
  source: string | null;
  upstream_revision?: string | null;
  source_hub?: string | null;
}

export interface DatasetOption extends Omit<DatasetRef, "sha256" | "case_count"> {
  sha256: string | null;
  case_count: number | null;
  managed?: boolean;
  title?: string | null;
  category?: string | null;
  benchmark?: string | null;
  tags?: string[];
  runnable?: boolean;
  unavailable_reason?: string | null;
  alternate_revision?: string | null;
  download_status?: "local" | "not_downloaded" | "downloading" | "downloaded" | "removing" | "failed" | "unavailable";
  downloadable?: boolean;
  removable?: boolean;
  cache_size_bytes?: number | null;
  cache_kind?: "prepared" | "snapshot" | null;
  download_error?: string | null;
  sampled?: boolean;
  overview?: BenchmarkOverview | null;
}

export interface DatasetCacheRemoval {
  dataset: DatasetOption;
  already_absent: boolean;
  removed_bytes: number;
  shared_bytes: number;
}

export interface DatasetCacheBatchRemoval {
  removed: DatasetCacheRemoval[];
  already_absent: DatasetOption[];
  skipped: Array<{ id: string; revision: string; reason: string }>;
}

export interface BenchmarkOverview {
  version: string;
  summary_zh?: string | null;
  summary_en?: string | null;
  modality: string | null;
  tags: string[];
  tag_labels: Record<string, string>;
  metrics: string[];
  primary_metric: string | null;
  few_shot: number | null;
  subset_count: number | null;
}

export interface BenchmarkDetail {
  description_zh: string | null;
  description_en: string | null;
  evaluation_split: string | null;
  aggregation: string | null;
  prompt_length_mean: number | null;
  prompt_length_max: number | null;
  paper_url: string | null;
  subsets: Array<{ name: string; sample_count: number | null }>;
}

export const downloadComparison = (left: string, right: string, format: "html" | "json") =>
  "/api/v1/tests/compare/export?" + new URLSearchParams({ left, right, format });

export interface Run {
  id: string;
  experiment_id: string;
  dataset: DatasetRef | null;
  mode: "quick" | "full";
  status: "running" | "completed" | "partial" | "failed" | "interrupted";
  phase: string;
  planned_requests: number;
  finished_requests: number;
  purpose?: "standard" | "rescore" | "pilot" | "control";
  diagnostic?: boolean;
  reasoning_parameters?: Record<string, unknown> | null;
  source_run_id?: string | null;
  scoring_errors: number;
  skipped_scoring: number;
  in_flight: number;
  returned: number;
  warmups_finished: number;
  warmups_planned: number;
  writer_backpressure: boolean;
  simulated: boolean;
  started_at: string;
  error: string | null;
}

interface Answer {
  correct: boolean | null;
  metric_value?: number | null;
  score_error?: string | null;
  observation: {
    answer: string; outcome: string; http_status: number | null;
    reasoning_observed: boolean; unfinished_thinking: boolean; limit_detail: string | null;
    usage: {completion_tokens: number; reasoning_tokens: number | null} | null;
  };
}

interface Performance {
  metric_version: "v1" | "v2" | "v3";
  visible_answers?: number | null;
  completed_answers?: number | null;
  reasoning_requests?: number | null;
  mean_ttft_ms: number | null;
  mean_tpot_ms: number | null;
  mean_e2e_ms: number | null;
  requests_per_s: number | null;
  total_tokens_per_s: number | null;
  reference_sizing?: "tokenizer" | "warmup" | "estimate" | null;
  side: "baseline" | "candidate";
  workload: string;
  concurrency: number;
  planned: number;
  observed: number;
  successful: number;
  outcomes: Record<string, number>;
  p95_ttft_ms: number | null;
  p95_first_answer_ms: number | null;
  p95_e2e_ms: number | null;
  p95_tpot_ms: number | null;
  usage_covered_successes: number;
  mean_prompt_tokens: number | null;
  mean_completion_tokens: number | null;
  output_tokens_per_s: number | null;
}

export interface EvaluationReport {
  run: Run;
  quality: {
    total_cases: number;
    paired_cases: number;
    baseline_scored: number;
    candidate_scored: number;
    baseline_correct: number;
    candidate_correct: number;
    regressions: number;
    improvements: number;
    paired_drop_pp: number | null;
  };
  cases: Array<{
    case: { id: string; prompt: string; expected: string; scorer: string };
    baseline: Answer | null;
    candidate: Answer | null;
  }>;
  performance: Performance[];
  limits: Array<{ metric: string; outcome: "passed" | "failed" | "insufficient"; limit: number; observed: number | null }>;
}

export function downloadReport(id: string, format: "html" | "csv" | "json") {
  return "/api/v1/runs/" + id + "/export?format=" + format;
}

export type TestKind = "quality" | "performance";

interface TestSettings {
  thinking_mode: ThinkingMode;
  reasoning_effort: string | null;
  thinking_budget?: number | null;
  name: string;
  request_deadline_s: number;
}

export interface QualityPlan extends TestSettings {
  kind: "quality";
  max_output_tokens: number | null;
  limit_scope: "total" | "subset";
  eval_batch_size: number;
  repeats: number;
  stream: boolean;
  top_k: number | null;
  strict_scoring: boolean;
  datasets?: DatasetSelection[];
  dataset_id?: string | null;
  dataset_revision?: string | null;
  subsets?: string[];
  sample_limit: number | null;
  sample_seed?: number | null;
  system_prompt: string | null;
  temperature: number | null;
  top_p?: number | null;
  seed?: number | null;
  frequency_penalty?: number | null;
  presence_penalty?: number | null;
}

export interface DatasetSelection {
  dataset_id: string;
  dataset_revision: string;
  subsets?: string[];
  sample_limit?: number | null;
  stratified?: boolean;
}

export function selectedBenchmarks(plan: QualityPlan): DatasetSelection[] {
  if (plan.datasets?.length) return plan.datasets;
  if (!plan.dataset_id || !plan.dataset_revision) return [];
  return [{ dataset_id: plan.dataset_id, dataset_revision: plan.dataset_revision, subsets: plan.subsets }];
}

export type PerformanceDataset = "fixed" | "line_by_line" | "openqa" | "longalpaca" | "share_gpt_zh" | "share_gpt_en" | "random"
  | "reference_corpus" | "real40_en" | "chinese32";

export interface PerformancePlan extends TestSettings {
  kind: "performance";
  max_output_tokens: number;
  rate_mode: "fixed" | "poisson";
  dataset?: PerformanceDataset;
  dataset_hub?: DatasetHub;
  prompt?: string | null;
  concurrency: number[];
  requests_per_level: number | number[];
  warmup_requests: number | number[];
  request_rate?: number | null;
  min_output_tokens?: number | null;
  min_prompt_length?: number | null;
  max_prompt_length?: number | null;
  tokenizer_path?: string | null;
  seed?: number;
  temperature?: number | null;
  top_p?: number | null;
}

export type TestPlanInput = QualityPlan | PerformancePlan;
type TestTarget = { deployment_id: string };
export type QualityTest = QualityPlan & TestTarget;
export type TestInput = TestPlanInput & TestTarget;

export interface SavedTestPlan {
  id: string;
  created_at: string;
  settings: TestPlanInput;
  built_in?: boolean;
  name_en?: string | null;
  description_zh?: string | null;
  description_en?: string | null;
}

export interface IndependentRun extends Run {
  dataset: DatasetRef | null;
  datasets?: RunDataset[];
  test: { settings: TestInput; deployment: Deployment };
}

interface ScoredCase {
  id: string;
  prompt: string;
  expected: string;
  scorer: string;
  subset?: string | null;
  dataset_index?: number;
  result: Answer | null;
}

export interface RunDataset {
  dataset: DatasetRef;
  sample_count: number;
}

interface DatasetScore extends RunDataset {
  truncated: number;
  scored_cases: number;
  correct_cases: number;
  metric_name: string | null;
  metric_mean: number | null;
}

export interface TestReport {
  output: {
    truncated: number; visible: number; reasoning_observed: number; usage_covered: number;
    completion_tokens: number; reasoning_tokens: number | null;
    thinking_status: "conflict" | "observed" | "reported_zero" | "unknown";
  };
  evidence: {requested_mode?: ThinkingMode | null; observation: Answer["observation"]; sequence: number; concurrency: number | null}[];
  run: IndependentRun;
  correct_cases: number;
  scored_cases: number;
  cases: ScoredCase[];
  datasets?: DatasetScore[];
  performance: Performance[];
  metric_name?: string | null;
  metric_mean?: number | null;
}

interface ComparedMetric { name: string; paired_cases: number; left_mean: number | null; right_mean: number | null; difference: number | null }
interface DatasetComparison extends RunDataset {
  quality: EvaluationReport["quality"] | null;
  metric: ComparedMetric | null;
}

export interface TestComparison {
  kind: TestKind;
  left: IndependentRun;
  right: IndependentRun;
  quality: EvaluationReport["quality"] | null;
  metric?: ComparedMetric | null;
  datasets?: DatasetComparison[];
  cases: Array<EvaluationReport["cases"][number] & { dataset_index?: number }>;
  levels: Array<{ concurrency: number; left: Performance; right: Performance }>;
  left_only_levels: number[];
  right_only_levels: number[];
}

export function downloadTest(id: string, format: "html" | "csv" | "json") {
  return "/api/v1/tests/" + id + "/export?format=" + format;
}
