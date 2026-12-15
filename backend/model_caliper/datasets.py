import hashlib
import json
import re
import unicodedata
from typing import Annotated, Literal

from pydantic import Field, JsonValue, StringConstraints, field_validator, model_validator

from .models import Contract, Label

Text = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=16384)]
MAX_CASE_PROMPT = 131_072
CasePrompt = Annotated[
    str, StringConstraints(strip_whitespace=True, min_length=1, max_length=MAX_CASE_PROMPT)
]
MAX_DATASET_CASES = 20_000
BINARY_METRICS = {"accuracy", "exact_match", "prompt_level_strict", "multi_choice_acc"}
DownloadStatus = Literal[
    "local", "not_downloaded", "downloading", "downloaded", "removing", "failed", "unavailable"
]


def strict_json(text: str) -> str:
    def object_pairs(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError("Duplicate JSON key")
            result[key] = value
        return result

    value = json.loads(text, object_pairs_hook=object_pairs)
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


class Case(Contract):
    id: Label
    prompt: CasePrompt
    expected: Text
    scorer: Label = "exact"
    choices: list[str] | None = None
    system_prompt: Text | None = None
    reference: str | list[str] | None = None
    scoring_metadata: dict[str, JsonValue] | None = None
    primary_metric: Label | None = None

    @property
    def subset_name(self) -> str | None:
        name, _, index = self.id.rpartition("-")
        return name if name and index.isdecimal() and self.scorer.startswith("evalscope-") else None

    @model_validator(mode="after")
    def validate_expected(self) -> "Case":
        if self.scorer == "json":
            strict_json(self.expected)
        elif self.scorer != "exact" and not re.fullmatch(r"evalscope-[a-z0-9_]+", self.scorer):
            raise ValueError("Unknown scoring rule.")
        if self.scorer == "evalscope-arc" and not self.choices:
            raise ValueError("ARC cases require choice text for official scoring.")
        return self


class DatasetInput(Contract):
    id: Label
    revision: Label
    cases: list[Case] = Field(min_length=1, max_length=MAX_DATASET_CASES)
    source: Label | None = None
    upstream_revision: Label | None = None
    source_hub: Label | None = None

    @field_validator("cases")
    @classmethod
    def unique_case_ids(cls, cases: list[Case]) -> list[Case]:
        if len({case.id for case in cases}) != len(cases):
            raise ValueError("Case IDs must be unique within a dataset.")
        return cases


class Dataset(DatasetInput):
    sha256: str

    @classmethod
    def freeze(cls, dataset: DatasetInput) -> "Dataset":
        payload = dataset.model_dump(exclude_none=True)
        canonical = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        return cls(**payload, sha256=hashlib.sha256(canonical.encode("utf-8")).hexdigest())


class DatasetVersion(Contract):
    id: str
    revision: str
    source: str | None = None


class BenchmarkOverview(Contract):
    version: str
    summary_zh: str | None = None
    summary_en: str | None = None
    modality: str | None = None
    tags: list[str] = Field(default_factory=list)
    tag_labels: dict[str, str] = Field(default_factory=dict)
    metrics: list[str] = Field(default_factory=list)
    primary_metric: str | None = None
    few_shot: int | None = None
    subset_count: int | None = None


class DatasetOption(DatasetVersion):
    case_count: int | None = None
    sha256: str | None = None
    managed: bool = False
    title: str | None = None
    category: str | None = None
    benchmark: str | None = None
    tags: list[str] = Field(default_factory=list)
    runnable: bool = True
    unavailable_reason: str | None = None
    source_hub: str | None = None
    alternate_revision: str | None = None
    download_status: DownloadStatus = "local"
    cache_kind: Literal["prepared", "snapshot"] | None = None
    downloadable: bool = False
    removable: bool = False
    cache_size_bytes: int | None = None
    download_error: str | None = None
    sampled: bool = False
    overview: BenchmarkOverview | None = None


class BenchmarkSubset(Contract):
    name: str
    sample_count: int | None = None


class BenchmarkDetail(Contract):
    description_zh: str | None = None
    description_en: str | None = None
    evaluation_split: str | None = None
    aggregation: str | None = None
    prompt_length_mean: float | None = None
    prompt_length_max: int | None = None
    paper_url: str | None = None
    subsets: list[BenchmarkSubset] = Field(default_factory=list)


class DatasetKey(Contract):
    id: Label
    revision: Label


class DatasetCacheRemoval(Contract):
    dataset: DatasetOption
    already_absent: bool
    removed_bytes: int
    shared_bytes: int


class DatasetCacheUsage(Contract):
    used_bytes: int


class DatasetCacheBatchInput(Contract):
    datasets: list[DatasetKey] = Field(min_length=1, max_length=1000)


class DatasetCacheSkip(DatasetKey):
    reason: Literal["dataset_cache_busy", "dataset_cache_not_found", "dataset_cache_remove_failed"]


class DatasetCacheBatchRemoval(Contract):
    removed: list[DatasetCacheRemoval]
    already_absent: list[DatasetOption]
    skipped: list[DatasetCacheSkip]


class DatasetRef(DatasetVersion):
    case_count: int
    sha256: str
    upstream_revision: str | None = None
    source_hub: str | None = None

    @classmethod
    def from_dataset(cls, dataset: Dataset) -> "DatasetRef":
        return cls(
            id=dataset.id,
            revision=dataset.revision,
            sha256=dataset.sha256,
            case_count=len(dataset.cases),
            source=dataset.source,
            upstream_revision=dataset.upstream_revision,
            source_hub=dataset.source_hub,
        )


STARTER = Dataset.freeze(
    DatasetInput(
        id="starter-qa",
        revision="v1",
        cases=[
            Case(id="multiply", prompt="17 乘以 6 等于多少？只输出阿拉伯数字。", expected="102"),
            Case(
                id="subtraction",
                prompt="仓库有 24 件物品，取走 9 件，还剩多少件？只输出阿拉伯数字。",
                expected="15",
            ),
            Case(
                id="retrieve-code", prompt="资料：北门代号 R7，南门代号 J2。只输出南门的代号。", expected="J2"
            ),
            Case(
                id="classification",
                prompt="“送货很快，包装完好。”情感是正面还是负面？只输出正面或负面。",
                expected="正面",
            ),
            Case(id="units", prompt="一小时有多少分钟？只输出阿拉伯数字。", expected="60"),
            Case(
                id="extract-json",
                prompt="从“颜色蓝色，数量三”提取信息。只输出 JSON 对象，键为 color 与 count，数量用整数。",
                expected='{"color":"蓝色","count":3}',
                scorer="json",
            ),
        ],
    )
)


def score(case: Case, answer: str) -> bool | None:
    if case.scorer == "json":
        try:
            return strict_json(answer) == strict_json(case.expected)
        except (ValueError, RecursionError):
            return False
    if case.scorer != "exact":
        from .evalscope_bridge import official_score

        return official_score(case, answer)

    def normalize(value: str) -> str:
        return " ".join(unicodedata.normalize("NFKC", value).split()).casefold()

    return normalize(answer) == normalize(case.expected)
