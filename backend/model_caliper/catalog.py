"""Discover EvalScope's bundled catalog without making hub requests."""

import json
import logging
import os
import re
from collections.abc import Mapping
from dataclasses import dataclass, replace
from functools import cache
from importlib.metadata import distribution
from typing import Literal

from .datasets import (
    BINARY_METRICS,
    MAX_CASE_PROMPT,
    BenchmarkDetail,
    BenchmarkOverview,
    BenchmarkSubset,
    DatasetOption,
)
from .evalscope_bridge import (
    BENCHMARKS,
    EVALSCOPE_VERSION,
    OfficialBenchmark,
    evalscope_installed,
    source_url,
)
from .humaneval import sandbox_available

log = logging.getLogger(__name__)

TAG_LABELS = {
    "Math": "数学",
    "MCQ": "选择题",
    "QA": "问答",
    "Knowledge": "知识",
    "Reasoning": "推理",
    "Commonsense": "常识",
    "Chinese": "中文",
    "ReadingComprehension": "阅读理解",
    "InstructionFollowing": "指令遵循",
    "MultiLingual": "多语言",
    "LongContext": "长上下文",
    "Coding": "代码",
    "Safety": "安全",
    "Hallucination": "幻觉",
    "Medical": "医学",
    "NER": "实体识别",
    "MultiModal": "多模态",
    "FunctionCalling": "工具调用",
    "MultiTurn": "多轮",
    "Agent": "智能体",
    "Decision": "决策",
    "Yes/No": "判断题",
}
MODALITY_LABELS = {"vlm": "视觉与多模态", "agent": "智能体与工具", "aigc": "内容生成"}
MEAN_METRICS = {"f1", "eq_bench_score", "chrf"}
MODELSCOPE_DATA_REVISIONS = {"AI-ModelScope/winogrande_val": "refs/convert/parquet"}
DatasetHub = Literal["modelscope", "huggingface"]


def default_dataset_hub() -> DatasetHub:
    return "huggingface" if os.environ.get("MODELCALIPER_DATASET_HUB") == "huggingface" else "modelscope"


def alternate_dataset_hub(hub: DatasetHub) -> DatasetHub:
    return "huggingface" if hub == "modelscope" else "modelscope"


@dataclass(frozen=True)
class CatalogSource:
    hub: str
    repository: str
    revision: str | None


@dataclass(frozen=True)
class CatalogEntry:
    option: DatasetOption
    benchmark: OfficialBenchmark | None
    download_source: CatalogSource | None = None
    detail: BenchmarkDetail | None = None


def category_for(kind: str, tags: set[str]) -> str:
    if kind in MODALITY_LABELS:
        return MODALITY_LABELS[kind]
    for candidates, label in (
        ({"Coding", "Agent", "FunctionCalling"}, "代码与工具"),
        ({"InstructionFollowing"}, "指令遵循"),
        ({"Math"}, "数学推理"),
        ({"Medical"}, "医学"),
        ({"NER", "MachineTranslation"}, "语言任务"),
        ({"Safety", "Hallucination"}, "安全与可靠性"),
        ({"LongContext", "Retrieval", "ReadingComprehension"}, "阅读理解"),
        ({"Commonsense"}, "科学与常识"),
        ({"Knowledge"}, "综合知识"),
        ({"Reasoning"}, "逻辑推理"),
    ):
        if tags & candidates:
            return label
    return "通用语言"


def primary_metric(meta: Mapping) -> str | None:
    metrics = meta.get("metrics") or []
    declared = meta.get("primary_metric")
    if isinstance(declared, str):
        return declared
    if isinstance(declared, dict):
        if not declared.get("dimensions") and declared.get("aggregation") in (None, "mean"):
            return declared.get("name")
        return None
    if len(metrics) != 1:
        return None
    item = metrics[0]
    return item if isinstance(item, str) else next(iter(item), None)


def benchmark_summary(description: str | None) -> str | None:
    if not description:
        return None
    for paragraph in re.split(r"\n\s*\n", description):
        lines = [
            line.strip()
            for line in paragraph.splitlines()
            if line.strip() and not line.lstrip().startswith(("#", "![", "<!--", "```", "|"))
        ]
        text = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", " ".join(lines))
        text = re.sub(r"\*\*|__|`", "", text).strip()
        if text:
            return text if len(text) <= 240 else text[:239].rstrip() + "…"
    return None


def overview_and_detail(
    document: Mapping,
    selected_subsets: tuple[str, ...] | None = None,
) -> tuple[BenchmarkOverview, BenchmarkDetail]:
    meta = document.get("meta") or {}
    stats = document.get("statistics") or {}
    readme = document.get("readme") or {}
    metrics = list(
        dict.fromkeys(
            name
            for item in meta.get("metrics") or []
            for name in ([item] if isinstance(item, str) else item if isinstance(item, dict) else [])
            if isinstance(name, str)
        )
    )
    declared = meta.get("primary_metric")
    main_metric = declared.get("name") if isinstance(declared, dict) else declared
    tags = meta.get("tags") or []
    subset_stats = {item["name"]: item.get("sample_count") for item in stats.get("subset_stats") or []}
    names = selected_subsets or tuple(meta.get("subset_list") or subset_stats)
    descriptions = {}
    for lang in ("zh", "en"):
        # The generated README repeats structured fields and appends a sample. Keep its narrative here.
        markdown = re.sub(r"\A\s*# [^\n]*\n", "", readme.get(lang) or "", count=1)
        descriptions[lang] = (
            re.split(
                r"^##\s+(?:Properties|Data Statistics|Sample Example|属性|数据统计|样例示例|示例样本)\s*$",
                markdown,
                maxsplit=1,
                flags=re.MULTILINE,
            )[0].strip()
            or None
        )
    english = descriptions["en"] or meta.get("description") or None
    overview = BenchmarkOverview(
        version=EVALSCOPE_VERSION,
        modality=meta.get("category"),
        tags=tags,
        metrics=metrics,
        summary_zh=benchmark_summary(descriptions["zh"]),
        summary_en=benchmark_summary(english),
        tag_labels={tag: TAG_LABELS[tag] for tag in tags if tag in TAG_LABELS},
        primary_metric=main_metric or (metrics[0] if len(metrics) == 1 else None),
        few_shot=meta.get("few_shot_num"),
        subset_count=len(names) or None,
    )
    prompt = stats.get("prompt_length") or {}
    detail = BenchmarkDetail(
        description_zh=descriptions["zh"],
        description_en=english,
        evaluation_split=meta.get("eval_split"),
        aggregation=meta.get("aggregation"),
        prompt_length_mean=prompt.get("mean"),
        prompt_length_max=prompt.get("max"),
        paper_url=meta.get("paper_url"),
        subsets=[BenchmarkSubset(name=name, sample_count=subset_stats.get(name)) for name in names],
    )
    return overview, detail


def catalog_requirement(meta: Mapping, statistics: Mapping, sample: Mapping) -> str | None:
    tags = set(meta.get("tags", []))
    if meta.get("category") == "agent" or tags & {"Agent", "FunctionCalling"}:
        return "需要工具调用与任务环境"
    if meta.get("category") != "llm" or tags & {"MultiModal", "Audio", "Video", "Grounding", "TextToSpeech"}:
        return "需要图像、音频、视频或其他专用执行入口"
    if meta.get("sandbox_config") or "Coding" in tags:
        return "需要隔离的代码执行环境"
    if "MultiTurn" in tags:
        return "需要多轮推理适配"
    if meta.get("requires_judge") or "Arena" in tags:
        return "需要额外配置裁判模型"
    if "Custom" in tags or not re.fullmatch(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+", meta.get("dataset_id") or ""):
        return "需要提供数据集或专用数据源"
    metric, aggregation = primary_metric(meta), meta.get("aggregation")
    if not (
        (metric in BINARY_METRICS and aggregation in ("mean", "weighted_mean", "f1"))
        or (metric in MEAN_METRICS and aggregation == "mean")
    ):
        return "需要额外的指标或聚合适配"
    count = statistics.get("total_samples")
    if not isinstance(count, int) or count <= 0:
        return "目录暂无可核对的样本规模"
    if ((statistics.get("prompt_length") or {}).get("max") or 0) > MAX_CASE_PROMPT:
        return "需要更长的文本上下文"
    messages = sample.get("input")
    if isinstance(messages, list) and (
        len(messages) not in (1, 2)
        or any(
            not isinstance(message, dict)
            or not isinstance(message.get("content"), str)
            or message.get("role") not in (None, "system", "user")
            for message in messages
        )
    ):
        return "需要多轮或非文本消息"
    return None


def check_adapter(name: str, metric: str | None = None):
    import evalscope.benchmarks  # noqa: F401 - Registers the upstream lazy index.
    from evalscope.api.benchmark import DefaultDataAdapter
    from evalscope.api.registry import BENCHMARK_REGISTRY
    from evalscope.constants import OutputType

    adapter_meta = BENCHMARK_REGISTRY[name]
    adapter = adapter_meta.data_adapter
    if OutputType.GENERATION not in adapter_meta.output_types or not issubclass(adapter, DefaultDataAdapter):
        return adapter_meta, "需要专用推理协议或任务执行器"
    if not adapter.scoring_policy.rule_supported:
        return adapter_meta, "需要额外配置裁判模型"
    if metric in MEAN_METRICS and adapter.aggregate_scores is not DefaultDataAdapter.aggregate_scores:
        return adapter_meta, "需要官方专项聚合器"
    methods = ("load", "load_dataset", "load_from_remote")
    # ANLI rewrites split names while still delegating to the supplied data-only loader.
    if name != "anli":
        methods += ("load_subset", "load_fewshot_subset")
    if any(getattr(adapter, method) is not getattr(DefaultDataAdapter, method) for method in methods):
        return adapter_meta, "需要专用的数据加载流程"
    return adapter_meta, None


@cache
def catalog(preferred_hub: DatasetHub | None = None) -> dict[tuple[str, str], CatalogEntry]:
    pinned = {(item.option.id, item.option.revision): CatalogEntry(item.option, item) for item in BENCHMARKS}
    if not evalscope_installed():
        return {
            key: CatalogEntry(
                entry.option.model_copy(
                    update={
                        "runnable": False,
                        "unavailable_reason": f"需要安装 EvalScope {EVALSCOPE_VERSION}",
                    }
                ),
                None,
            )
            for key, entry in pinned.items()
        }
    import evalscope.benchmarks  # noqa: F401 - Registers the upstream lazy index.
    from evalscope.api.registry import BENCHMARK_REGISTRY
    from evalscope.utils.resource_utils import load_benchmark_data

    package = distribution("evalscope")
    root = package.locate_file("evalscope/benchmarks")
    index = json.loads((root / "_index.json").read_text(encoding="utf-8"))
    documents = load_benchmark_data()
    prefer_hf = (preferred_hub or default_dataset_hub()) == "huggingface"
    discovered = {}
    for name in sorted(index):
        document = documents.get(name) or {}
        meta, stats = document.get("meta") or {}, document.get("statistics") or {}
        tags = meta.get("tags") or []
        localized = list(dict.fromkeys([*tags, *(TAG_LABELS[tag] for tag in tags if tag in TAG_LABELS)]))
        profiles = [item for item in BENCHMARKS if item.name == name]
        reason = (
            catalog_requirement(meta, stats, (document.get("sample_example") or {}).get("data") or {})
            if meta
            else "暂无题库说明"
        )
        # Only this specific Python benchmark has a dedicated isolated scorer.
        if name == "humaneval" and reason == "需要隔离的代码执行环境":
            reason = None if sandbox_available() else "HumanEval 需要安装 wasi-python 隔离环境"
        repo, hub, revision, native_version = meta.get("dataset_id") or "", "modelscope", None, "catalog"
        if reason is None or (prefer_hf and meta):
            try:
                if reason is None:
                    adapter, reason = check_adapter(name, primary_metric(meta))
                else:
                    adapter = BENCHMARK_REGISTRY[name]
                if prefer_hf:
                    repo = adapter.hf_dataset_id or ""
                    revision = adapter.dataset_source.resolve_revision("huggingface") if repo else None
                    native_version = adapter.evaluation_version if reason is None and repo else "hf-catalog"
                else:
                    repo = adapter.dataset_source.resolve_dataset_id(hub)
                    revision = adapter.dataset_source.resolve_revision(hub) or MODELSCOPE_DATA_REVISIONS.get(
                        repo
                    )
                    native_version = f"ms-{adapter.evaluation_version}"
            except (ImportError, LookupError, ValueError, AttributeError, TypeError):
                log.warning("Could not inspect EvalScope adapter %s", name, exc_info=True)
                reason = reason or "当前环境缺少该适配器或依赖"
                if prefer_hf:
                    repo = ""
        if prefer_hf:
            hub = "huggingface"
            if not repo or not meta:
                repo, revision, native_version = "", None, "hf-catalog"
                reason = "该题库未提供 Hugging Face 数据源"
        historical = (
            next((item for item in profiles if item.repository == repo), None)
            if hub == "huggingface"
            else None
        )
        if historical and revision is None:
            revision = historical.upstream_revision
        if reason is None:
            for profile in profiles:
                benchmark = (
                    profile
                    if hub == "huggingface" and profile.repository == repo
                    else replace(
                        profile,
                        repository=repo,
                        hub=hub,
                        upstream_revision=revision,
                        native_version=native_version,
                        primary_metric=primary_metric(meta),
                    )
                )
                overview, detail = overview_and_detail(document, benchmark.subsets)
                option = benchmark.option.model_copy(update={"tags": localized, "overview": overview})
                discovered[(option.id, option.revision)] = CatalogEntry(
                    option,
                    benchmark,
                    CatalogSource(benchmark.hub, benchmark.repository, benchmark.upstream_revision),
                    detail,
                )
            if any(profile.subsets is None for profile in profiles):
                continue
        slug = name.replace("_", "-")
        benchmark, count = None, stats.get("total_samples") or None
        category = category_for(meta.get("category", ""), set(tags))
        title = meta.get("pretty_name") or name
        if reason is None:
            benchmark = OfficialBenchmark(
                slug,
                title,
                category,
                name,
                repo,
                revision,
                count,
                hub=hub,
                native_version=native_version,
                primary_metric="accuracy" if name == "humaneval" else primary_metric(meta),
            )
            option = benchmark.option.model_copy(update={"tags": localized})
        else:
            option = DatasetOption(
                id=f"evalscope-{slug}",
                title=title,
                benchmark=name,
                case_count=count,
                revision=f"evalscope-{EVALSCOPE_VERSION}-{native_version}",
                category=category,
                source=source_url(hub, repo, revision) if "/" in repo else None,
                managed=True,
                tags=localized,
                runnable=False,
                unavailable_reason=reason,
                source_hub=hub if prefer_hf or "/" in repo else None,
            )
        source = (
            CatalogSource(hub, repo, revision)
            if re.fullmatch(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+", repo)
            else None
        )
        overview, detail = overview_and_detail(document)
        discovered[(option.id, option.revision)] = CatalogEntry(
            option.model_copy(update={"overview": overview}),
            benchmark,
            source,
            detail,
        )
    return discovered
