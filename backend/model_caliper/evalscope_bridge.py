"""EvalScope's catalog entries, dataset loader, and scoring adapters."""

import os
import re
from collections.abc import Callable
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from functools import cache, partial
from importlib.metadata import PackageNotFoundError, version
from math import isfinite
from pathlib import Path
from typing import TYPE_CHECKING

from .datasets import MAX_DATASET_CASES, Case, Dataset, DatasetInput, DatasetOption

if TYPE_CHECKING:
    from evalscope.api.benchmark import DataAdapter
    from evalscope.api.dataset import Sample

EVALSCOPE_VERSION = "1.15.1"
_prepared_paths: ContextVar[set[Path] | None] = ContextVar("evalscope_prepared_paths", default=None)


def dataset_cache_root() -> Path:
    return Path(os.environ.get("MODELCALIPER_DATASET_CACHE_DIR", ".modelcaliper/evalscope-cache")).resolve()


@contextmanager
def track_prepared_cache():
    paths: set[Path] = set()
    token = _prepared_paths.set(paths)
    try:
        yield paths
    finally:
        _prepared_paths.reset(token)


@dataclass(frozen=True)
class OfficialBenchmark:
    slug: str
    title: str
    category: str
    name: str
    repository: str
    upstream_revision: str | None
    case_count: int
    subsets: tuple[str, ...] | None = None
    hub: str = "huggingface"
    native_version: str | None = None
    primary_metric: str | None = None

    @property
    def option(self) -> DatasetOption:
        return DatasetOption(
            id=f"evalscope-{self.slug}",
            revision=f"evalscope-{EVALSCOPE_VERSION}-{self.native_version or self.upstream_revision[:12]}",
            case_count=self.case_count,
            managed=True,
            source=source_url(self.hub, self.repository, self.upstream_revision),
            title=self.title,
            category=self.category,
            benchmark=self.name,
            source_hub=self.hub,
            sampled=self.case_count > MAX_DATASET_CASES,
        )


def source_url(hub: str, repository: str, revision: str | None = None) -> str:
    if hub == "modelscope":
        return f"https://modelscope.cn/datasets/{repository}"
    base = f"https://huggingface.co/datasets/{repository}"
    return f"{base}/tree/{revision}" if revision else base


ARC_REVISION = "210d026faf9955653af8916fad021475a3f00453"
RACE_REVISION = "2fec9fd81f1dc971569a9b729c43f2f0e6436637"
BENCHMARKS = (
    OfficialBenchmark(
        "gsm8k",
        "GSM8K",
        "数学推理",
        "gsm8k",
        "openai/gsm8k",
        "740312add88f781978c0658806c59bc2815b9866",
        1319,
    ),
    OfficialBenchmark(
        "math-500",
        "MATH-500",
        "数学推理",
        "math_500",
        "HuggingFaceH4/MATH-500",
        "6e4ed1a2a79af7d8630a6b768ec859cb5af4d3be",
        500,
    ),
    OfficialBenchmark(
        "ceval-selected",
        "C-Eval · 计算机网络、数学与近代史",
        "综合知识",
        "ceval",
        "ceval/ceval-exam",
        "617524a00b307ff6f9933702f724131fe12ca7ce",
        60,
        ("computer_network", "high_school_mathematics", "modern_chinese_history"),
    ),
    OfficialBenchmark(
        "mmlu",
        "MMLU · 57 科",
        "综合知识",
        "mmlu",
        "cais/mmlu",
        "c30699e8356da336a370243923dbaf21066bb9fe",
        14042,
    ),
    OfficialBenchmark(
        "arc-easy", "ARC-Easy", "科学与常识", "arc", "allenai/ai2_arc", ARC_REVISION, 2376, ("ARC-Easy",)
    ),
    OfficialBenchmark(
        "arc-challenge",
        "ARC-Challenge",
        "科学与常识",
        "arc",
        "allenai/ai2_arc",
        ARC_REVISION,
        1172,
        ("ARC-Challenge",),
    ),
    OfficialBenchmark(
        "piqa",
        "PIQA",
        "科学与常识",
        "piqa",
        "extraordinarylab/piqa",
        "ad8f0bf261c72e561c3079b873859d90175032de",
        1838,
    ),
    OfficialBenchmark(
        "winogrande",
        "WinoGrande",
        "科学与常识",
        "winogrande",
        "liyucheng/winogrande_val",
        "c41f8b586728257fecacb85881fd7ba373ffefdc",
        1267,
    ),
    OfficialBenchmark(
        "boolq",
        "BoolQ",
        "阅读理解",
        "boolq",
        "google/boolq",
        "35b264d03638db9f4ce671b711558bf7ff0f80d5",
        3270,
    ),
    OfficialBenchmark(
        "race-middle", "RACE-Middle", "阅读理解", "race", "ehovy/race", RACE_REVISION, 1436, ("middle",)
    ),
    OfficialBenchmark(
        "race-high", "RACE-High", "阅读理解", "race", "ehovy/race", RACE_REVISION, 3498, ("high",)
    ),
)


def evalscope_installed() -> bool:
    try:
        return version("evalscope") == EVALSCOPE_VERSION
    except PackageNotFoundError:
        return False


def require_evalscope() -> None:
    if not evalscope_installed():
        raise ValueError(f"Install EvalScope {EVALSCOPE_VERSION} to use these official benchmarks.")


def resolve_hf_revision(benchmark: OfficialBenchmark, cache_dir: Path) -> str:
    from filelock import FileLock
    from huggingface_hub import HfApi

    declared = benchmark.upstream_revision
    if declared and re.fullmatch(r"[a-f0-9]{40}", declared):
        return declared
    refs = cache_dir / "versions"
    refs.mkdir(parents=True, exist_ok=True)
    target = refs / f"{benchmark.slug}-{EVALSCOPE_VERSION}-{benchmark.native_version}.txt"
    with FileLock(str(target) + ".lock"):
        if target.is_file():
            cached = target.read_text(encoding="ascii").strip()
            if re.fullmatch(r"[a-f0-9]{40}", cached):
                return cached
        info = HfApi().dataset_info(benchmark.repository, revision=declared, timeout=20)
        if not info.sha or not re.fullmatch(r"[a-f0-9]{40}", info.sha):
            raise ValueError("The dataset source did not provide a commit identifier.")
        pending = target.with_suffix(".tmp")
        pending.write_text(info.sha, encoding="ascii")
        pending.replace(target)
        return info.sha


def data_only_loader(load, preferred_loader=None):
    def safe_load(subset, data_loader):
        loader = preferred_loader or data_loader
        paths = _prepared_paths.get()
        if paths is not None:

            class TrackedLoader(loader):
                def load(self):
                    loaded = super().load()
                    path = Path(self._dataset_cache_dir()).resolve()
                    if path.is_dir():
                        paths.add(path)
                    return loaded

            loader = TrackedLoader
        return load(subset, data_loader=partial(loader, trust_remote=False))

    return safe_load


def aime_record_to_sample(convert: Callable[[dict], "Sample"], record: dict) -> "Sample":
    # The AIME adapter expects textual answers. Convert before its truthiness check so integer zero is retained.
    numeric_answers = {
        field: str(record[field]) for field in ("answer", "solution") if type(record.get(field)) is int
    }
    return convert(record | numeric_answers)


def configure_official_adapter(adapter: "DataAdapter", *, text_dataset: bool) -> "DataAdapter":
    from evalscope.api.benchmark import DefaultDataAdapter

    if adapter.name in {"aime24", "aime25", "aime26"}:
        adapter.record_to_sample = partial(aime_record_to_sample, adapter.record_to_sample)
    if not isinstance(adapter, DefaultDataAdapter):
        return adapter
    loader = None
    if adapter.dataset_hub == "modelscope" and text_dataset:
        from .modelscope_loader import modelscope_loader

        subsets = [adapter.default_subset] if adapter.reformat_subset else adapter.subset_list
        if adapter.split_as_subset:
            requested = {(adapter.default_subset, subset) for subset in subsets}
        else:
            splits = [adapter.eval_split]
            if adapter.few_shot_num and adapter.train_split:
                splits.append(adapter.train_split)
            requested = {(subset, split) for subset in subsets for split in splits if split}
        loader = modelscope_loader(allow_unnamed=adapter.few_shot_num == 0, requested=requested)
    if type(adapter).load_subset is DefaultDataAdapter.load_subset:
        adapter.load_subset = data_only_loader(adapter.load_subset, loader)
    if type(adapter).load_fewshot_subset is DefaultDataAdapter.load_fewshot_subset:
        adapter.load_fewshot_subset = data_only_loader(adapter.load_fewshot_subset, loader)
    return adapter


def load_benchmark(benchmark: OfficialBenchmark) -> Dataset:
    from evalscope.api.registry import BENCHMARK_REGISTRY, get_benchmark
    from evalscope.config import TaskConfig

    option = benchmark.option
    cache_dir = dataset_cache_root()
    name = benchmark.name
    revision = (
        resolve_hf_revision(benchmark, cache_dir)
        if benchmark.hub == "huggingface"
        else benchmark.upstream_revision or "master"
    )
    revision_field = "hf_dataset_revision" if benchmark.hub == "huggingface" else "dataset_revision"
    dataset_args = {revision_field: revision}
    if benchmark.subsets is not None:
        dataset_args["subset_list"] = list(benchmark.subsets)
    subset_limit = None
    if option.sampled:
        meta = BENCHMARK_REGISTRY[name]
        subset_limit = max(1, MAX_DATASET_CASES // max(1, len(benchmark.subsets or meta.subset_list)))
    config = TaskConfig(
        model="model-caliper",
        eval_type="openai_api",
        dataset_hub=benchmark.hub,
        dataset_dir=str(cache_dir.resolve()),
        datasets=[name],
        seed=42,
        dataset_args={name: dataset_args},
        limit=subset_limit,
    )
    adapter = configure_official_adapter(get_benchmark(name, config=config), text_dataset=True)
    if adapter.dataset_revision != revision or adapter.dataset_id != benchmark.repository:
        raise ValueError(f"EvalScope did not apply the pinned source for {name}.")
    if benchmark.subsets is not None and tuple(adapter.subset_list) != benchmark.subsets:
        raise ValueError(f"EvalScope did not apply the selected subsets for {name}.")
    subsets = adapter.load_dataset()
    sample_count = sum(len(samples) for samples in subsets.values())
    if (not benchmark.native_version or name == "humaneval") and sample_count != benchmark.case_count:
        raise ValueError(f"Unexpected {name} sample count: {sample_count}.")

    cases = [
        freeze_sample(benchmark, subset, index, sample)
        for subset, samples in subsets.items()
        for index, sample in enumerate(samples, start=1)
    ]
    if option.sampled:
        cases = cases[:MAX_DATASET_CASES]
    return Dataset.freeze(
        DatasetInput(
            id=option.id,
            revision=option.revision,
            source=source_url(benchmark.hub, benchmark.repository, revision),
            cases=cases,
            upstream_revision=(revision or "default") if benchmark.native_version else None,
            source_hub=benchmark.hub if benchmark.native_version and benchmark.hub == "modelscope" else None,
        )
    )


def freeze_sample(benchmark: OfficialBenchmark, subset: str, index: int, sample: "Sample") -> Case:
    name = benchmark.name
    messages = sample.input
    if not isinstance(messages, list) or sample.tools or sample.sandbox or sample.setup or sample.files:
        raise ValueError(f"Unexpected prompt structure for {name} / {subset}.")
    roles = [message.role for message in messages]
    if roles not in (["user"], ["system", "user"]):
        raise ValueError(f"Unsupported prompt roles {roles}.")
    prompt = messages[-1].content
    if not isinstance(prompt, str) or (len(messages) == 2 and not isinstance(messages[0].content, str)):
        raise ValueError(f"Unexpected prompt or answer in {name} / {subset}.")
    native = benchmark.native_version is not None
    expected = sample.target if isinstance(sample.target, str) else " / ".join(sample.target)
    return Case(
        id=f"{subset}-{index:04d}",
        prompt=prompt,
        expected=expected or "由 EvalScope 检查指令约束",
        scorer="evalscope-" + name,
        choices=sample.choices or None,
        system_prompt=messages[0].content if len(messages) == 2 else None,
        primary_metric=benchmark.primary_metric,
        reference=sample.target if native else None,
        scoring_metadata=sample.model_dump(mode="json", include={"metadata"})["metadata"] if native else None,
    )


@cache
def scoring_adapter(name: str):
    require_evalscope()
    from evalscope.api.registry import get_benchmark

    return get_benchmark(name)


def official_value(case: "Case", answer: str) -> float | None:
    from evalscope.api.dataset import Sample
    from evalscope.api.evaluator import TaskState

    adapter = scoring_adapter(case.scorer.removeprefix("evalscope-"))
    sample = Sample(
        input=case.prompt,
        target=case.reference if case.reference is not None else case.expected,
        choices=case.choices or [],
        metadata=case.scoring_metadata or {},
    )
    state = TaskState(model="model-caliper", sample=sample)
    prediction = adapter.filter_prediction(answer, state)
    if case.scorer == "evalscope-humaneval":
        from .humaneval import check_solution

        # The upstream match_score can execute locally when no sandbox is configured.
        return float(check_solution(case.scoring_metadata or {}, prediction))
    scored = adapter.match_score(answer, prediction, state.target, state)
    if not scored.status.is_usable:
        return None
    metric = case.primary_metric or scored.main_score_name
    accuracy = scored.value.get(metric)
    if case.primary_metric and metric not in scored.value:
        from evalscope.metrics.semantics.legacy_identity import migrate_legacy_identity

        matching = [
            value
            for key, value in scored.value.items()
            if migrate_legacy_identity(key, None, benchmark_name=adapter.name).name == metric
        ]
        if len(matching) == 1:
            accuracy = matching[0]
    return float(accuracy) if isinstance(accuracy, (int, float)) and isfinite(accuracy) else None


def official_score(case: "Case", answer: str) -> bool | None:
    value = official_value(case, answer)
    if value not in (0, 1):
        if case.primary_metric:
            return None
        raise ValueError("The official scorer produced no binary accuracy result.")
    return bool(value)
