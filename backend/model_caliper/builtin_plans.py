"""Versioned, read-only templates derived from the project's two test protocols."""

from datetime import UTC, datetime
from uuid import NAMESPACE_URL, UUID, uuid5

from .catalog import DatasetHub, catalog
from .test_config import DatasetSelection, PerformancePlan, QualityPlan, SavedTestPlan, TestKind

PUBLISHED_AT = datetime(2026, 12, 15, tzinfo=UTC)
PRESET_VERSION = 2
PRESET_REVISIONS = {
    "performance-real40": 3,  # Public corpus v1.1
    "quantization-smoke": 3,
    "quantization-text-initial": 3,
    "quantization-text-full": 3,
}
REQUEST_DEADLINE_S = 15 * 60
QUALITY_OUTPUT = 16 * 1024
NATURAL_OUTPUT = 8 * 1024
TEXT_BENCHMARKS = ("evalscope-mmlu-pro", "evalscope-gpqa-diamond", "evalscope-ifbench", "evalscope-aime25")
HUMANEVAL = "evalscope-humaneval"

# A template ID identifies a version of the workload. Keep old IDs protected when adding new versions.
QUALITY_PRESETS = (
    (
        "quantization-smoke",
        "量化快筛 · 60题",
        "Quantization smoke · 60 questions",
        "MMLU-Pro 20、GPQA 10、IFBench 20、AIME 2025 10。先看评分覆盖率，触顶题可在报告中单独试测 32K。",
        "MMLU-Pro 20, GPQA 10, IFBench 20 and AIME 2025 10. Check scoring coverage first. Pilot capped samples at 32K from the report.",
        (20, 10, 20, 10),
    ),
    (
        "quantization-text-initial",
        "量化文本初测 · 728题",
        "Quantization text panel · 728 questions",
        "MMLU-Pro 300、GPQA 198、IFBench 200、AIME 2025 30。沿用初测题量，在当前题库固定抽样。",
        "MMLU-Pro 300, GPQA 198, IFBench 200 and AIME 2025 30. Fixed sampling from the current revisions.",
        (300, 198, 200, 30),
    ),
    (
        "quantization-text-full",
        "量化文本全量 · 12,560题",
        "Full quantization text panel · 12,560 questions",
        "MMLU-Pro、GPQA Diamond、IFBench 和 AIME 2025 四项全量。适合正式回归，耗时较长。",
        "Runs all items in MMLU-Pro, GPQA Diamond, IFBench and AIME 2025 for a full text regression.",
        (None, None, None, None),
    ),
)
CODE_PANELS = {
    "quantization-smoke": ("量化快筛 · 70题", "Quantization smoke · 70 questions", 10),
    "quantization-text-initial": ("量化初测 · 892题", "Quantization panel · 892 questions", 164),
    "quantization-text-full": ("量化全量 · 12,724题", "Full quantization panel · 12,724 questions", None),
}
PERFORMANCE_PRESETS = (
    (
        "performance-short",
        "固定语料快测 · 短输入",
        "Reference corpus · short input",
        "目标输入 512 Token，输出上限 128。并发 1、4、8 各发 8、16、32 条。看首输出与吞吐，思考模型可能没有正文。",
        "Target 512 input tokens, 128 output cap. C1/C4/C8 with 8/16/32 requests. Check TTFT and throughput. Reasoning may use the full cap.",
        {
            "dataset": "reference_corpus",
            "max_prompt_length": 512,
            "max_output_tokens": 128,
            "concurrency": (1, 4, 8),
            "requests_per_level": (8, 16, 32),
            "warmup_requests": (1, 4, 8),
        },
    ),
    (
        "performance-document",
        "固定语料快测 · 长输入",
        "Reference corpus · long input",
        "目标输入 8,192 Token，输出上限 512。并发 1、4、8 各发 8、16、32 条。看长输入下的首输出与吞吐，触顶仍计入吞吐。",
        "Target 8,192 input tokens, 512 output cap. C1/C4/C8 with 8/16/32 requests. Check TTFT and throughput, including capped responses.",
        {
            "dataset": "reference_corpus",
            "max_prompt_length": 8192,
            "max_output_tokens": 512,
            "concurrency": (1, 4, 8),
            "requests_per_level": (8, 16, 32),
            "warmup_requests": (1, 4, 8),
        },
    ),
    (
        "performance-real40",
        "真实任务 · 英文 Real40",
        "Real tasks · English Real40",
        "英文 40 题，C1/C4 各跑一轮，输出上限 8K。关注首正文、正常完成率和截断数。",
        "40 English prompts at C1 and C4, 8K output cap. Check time to first answer, completion rate and truncations.",
        {
            "dataset": "real40_en",
            "max_output_tokens": NATURAL_OUTPUT,
            "concurrency": (1, 4),
            "requests_per_level": 40,
            "warmup_requests": (1, 4),
        },
    ),
    (
        "performance-chinese32",
        "真实任务 · 中文业务单轮",
        "Real tasks · Chinese single-turn",
        "中文 32 道单轮题，C1/C4 各跑一轮，输出上限 8K。覆盖问答、文档、摘要和结构化输出，关注首正文与正常完成率。",
        "32 Chinese single-turn prompts at C1 and C4, 8K output cap. Check time to first answer and completion rate across mixed tasks.",
        {
            "dataset": "chinese32",
            "max_output_tokens": NATURAL_OUTPUT,
            "concurrency": (1, 4),
            "requests_per_level": 32,
            "warmup_requests": (1, 4),
        },
    ),
)


def preset_id(key: str, version: int) -> UUID:
    return uuid5(NAMESPACE_URL, f"urn:modelcaliper:built-in:v{version}:{key}")


BUILT_IN_IDS = frozenset(
    preset_id(row[0], version)
    for row in (*QUALITY_PRESETS, *PERFORMANCE_PRESETS)
    for version in range(1, PRESET_REVISIONS.get(row[0], PRESET_VERSION) + 1)
)


def built_in_plan(
    key: str,
    settings: QualityPlan | PerformancePlan,
    name_en: str,
    zh: str,
    en: str,
    *,
    version: int | None = None,
) -> SavedTestPlan:
    return SavedTestPlan(
        id=preset_id(key, version or PRESET_REVISIONS.get(key, PRESET_VERSION)),
        created_at=PUBLISHED_AT,
        settings=settings,
        built_in=True,
        name_en=name_en,
        description_zh=zh,
        description_en=en,
    )


def built_in_plans(kind: TestKind, hub: DatasetHub) -> list[SavedTestPlan]:
    if kind == "performance":
        return [
            built_in_plan(
                key,
                PerformancePlan(
                    name=name,
                    request_deadline_s=REQUEST_DEADLINE_S,
                    thinking_mode="default",
                    temperature=0,
                    top_p=1,
                    dataset_hub=hub,
                    **options,
                ),
                name_en,
                zh,
                en,
            )
            for key, name, name_en, zh, en, options in PERFORMANCE_PRESETS
        ]

    revisions = {
        entry.option.id: entry.option.revision for entry in catalog(hub).values() if entry.option.runnable
    }
    plans = []
    if all(identifier in revisions for identifier in TEXT_BENCHMARKS):
        for key, name, name_en, zh, en, counts in QUALITY_PRESETS:
            benchmarks = TEXT_BENCHMARKS
            version = PRESET_VERSION
            if HUMANEVAL in revisions:
                name, name_en, code_limit = CODE_PANELS[key]
                version = PRESET_REVISIONS[key]
                benchmarks += (HUMANEVAL,)
                counts += (code_limit,)
                total = code_limit or 164
                zh += f"另含 HumanEval {total} 题，隔离执行 Python 测试。"
                en += f" Includes {total} HumanEval problems with sandboxed Python checks."
            selections = tuple(
                DatasetSelection(
                    dataset_id=identifier,
                    dataset_revision=revisions[identifier],
                    sample_limit=count,
                    stratified=identifier == "evalscope-mmlu-pro" and count is not None,
                )
                for identifier, count in zip(benchmarks, counts, strict=True)
            )
            settings = QualityPlan(
                name=name,
                datasets=selections,
                sample_seed=17,
                seed=17,
                temperature=0,
                eval_batch_size=1,
                repeats=1,
                stream=True,
                thinking_mode="default",
                max_output_tokens=QUALITY_OUTPUT,
                request_deadline_s=REQUEST_DEADLINE_S,
            )
            plans.append(
                built_in_plan(
                    key,
                    settings,
                    name_en,
                    "每题输出上限 16K，超时 15 分钟。思考可能占用输出额度。" + zh,
                    "16K output cap and 15 minutes per request. Reasoning may count toward the cap. " + en,
                    version=version,
                )
            )
    return plans
