"""Reusable plans and configuration snapshots for independent tests."""

from datetime import UTC, datetime
from random import Random
from typing import Annotated, Literal, TypeVar
from uuid import UUID, uuid4

from pydantic import Field, StringConstraints, field_validator, model_validator

from .datasets import MAX_DATASET_CASES, Case
from .models import Contract, Deployment, Label

TestKind = Literal["quality", "performance"]
PerformanceDataset = Literal[
    "fixed",
    "line_by_line",
    "openqa",
    "longalpaca",
    "share_gpt_zh",
    "share_gpt_en",
    "random",
    "reference_corpus",
    "real40_en",
    "chinese32",
]
PERFORMANCE_HUB_DATASETS = frozenset({"openqa", "longalpaca", "share_gpt_zh", "share_gpt_en"})
PERFORMANCE_NATURAL_DATASETS = frozenset({"real40_en", "chinese32"})
RequestCount = Annotated[int, Field(ge=1, le=200)]
WarmupCount = Annotated[int, Field(ge=0, le=16)]
Prompt = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=65536)]
Seed = Annotated[int, Field(ge=0, le=2_147_483_647)]
GENERATION_FIELDS = (
    "temperature",
    "top_p",
    "seed",
    "frequency_penalty",
    "presence_penalty",
    "top_k",
    "reasoning_effort",
    "thinking_mode",
    "thinking_budget",
)
Sample = TypeVar("Sample")


class TestSettings(Contract):
    thinking_mode: Literal["default", "on", "off", "legacy_on"] = "default"
    reasoning_effort: Label | None = None
    thinking_budget: int | None = Field(default=None, ge=1, le=131072)

    @model_validator(mode="before")
    @classmethod
    def legacy_thinking(cls, data):
        if isinstance(data, dict) and "enable_thinking" in data:
            data = dict(data)
            enabled = data.pop("enable_thinking")
            if not isinstance(enabled, bool):
                raise ValueError("enable_thinking must be boolean")
            data.setdefault("thinking_mode", "legacy_on" if enabled else "default")
        return data

    name: Label
    request_deadline_s: float = Field(default=60, ge=0.1, le=1800)
    max_output_tokens: int = Field(default=256, ge=1, le=131072)


class DatasetSelection(Contract):
    dataset_id: Label
    dataset_revision: Label
    subsets: tuple[Label, ...] = Field(default=(), max_length=4096)
    sample_limit: int | None = Field(default=None, ge=1, le=MAX_DATASET_CASES)
    stratified: bool = False

    @property
    def key(self) -> tuple[str, str]:
        return self.dataset_id, self.dataset_revision

    @field_validator("subsets")
    @classmethod
    def unique_subsets(cls, subsets: tuple[str, ...]) -> tuple[str, ...]:
        if len(set(subsets)) != len(subsets):
            raise ValueError("Dataset subsets must be unique.")
        return subsets

    def eligible_samples(self, cases: list[Case]) -> list[Case]:
        subsets = set(self.subsets)
        selected = [case for case in cases if case.subset_name in subsets] if subsets else cases
        if not selected or (subsets and subsets != {case.subset_name for case in selected}):
            raise ValueError("The selected subsets have no available samples in this dataset revision.")
        return selected


class QualityPlan(TestSettings):
    kind: Literal["quality"] = "quality"
    # Missing fields in saved plans and historical snapshots retain the original protocol.
    max_output_tokens: int | None = Field(default=256, ge=1, le=131072)
    limit_scope: Literal["total", "subset"] = "total"
    eval_batch_size: int = Field(default=1, ge=1, le=64)
    repeats: int = Field(default=1, ge=1, le=32)
    stream: bool = True
    top_k: int | None = Field(default=None, ge=1)
    strict_scoring: bool = False
    dataset_id: Label | None = None
    dataset_revision: Label | None = None
    subsets: tuple[Label, ...] = Field(default=(), max_length=4096)
    datasets: tuple[DatasetSelection, ...] = ()
    sample_limit: (
        Annotated[int, Field(ge=1, le=MAX_DATASET_CASES)] | Annotated[float, Field(gt=0, lt=1)] | None
    ) = None
    sample_seed: Seed | None = None
    system_prompt: Prompt | None = None
    temperature: float | None = Field(default=None, ge=0, le=2)
    top_p: float | None = Field(default=None, gt=0, le=1)
    seed: Seed | None = None
    frequency_penalty: float | None = Field(default=None, ge=-2, le=2)
    presence_penalty: float | None = Field(default=None, ge=-2, le=2)

    @model_validator(mode="after")
    def validate_datasets(self) -> "QualityPlan":
        selections = self.dataset_selections()
        if self.limit_scope == "total" and isinstance(self.sample_limit, float):
            raise ValueError("Fractional limits apply per subset. Use an integer for a combined cap.")
        if len({selection.key for selection in selections}) != len(selections):
            raise ValueError("Dataset revisions must be unique.")
        return self

    def dataset_selections(self) -> tuple[DatasetSelection, ...]:
        if self.datasets:
            if self.dataset_id is not None or self.dataset_revision is not None or self.subsets:
                raise ValueError("Use one format for the dataset selection.")
            return self.datasets
        if self.dataset_id is None or self.dataset_revision is None:
            raise ValueError("Select at least one dataset revision.")
        return (
            DatasetSelection(
                dataset_id=self.dataset_id, dataset_revision=self.dataset_revision, subsets=self.subsets
            ),
        )

    def take_samples(self, samples: list[Sample]) -> list[Sample]:
        if self.limit_scope == "subset":
            return samples
        if self.sample_seed is None or self.sample_limit is None or self.sample_limit >= len(samples):
            return samples[: self.sample_limit]
        indices = sorted(Random(self.sample_seed).sample(range(len(samples)), self.sample_limit))
        return [samples[index] for index in indices]

    def dataset_samples(self, selection: DatasetSelection, cases: list[Case]) -> list[Case]:
        samples = selection.eligible_samples(cases)
        if self.limit_scope == "subset" and self.sample_limit is not None:
            subsets: dict[str | None, list[int]] = {}
            for index, case in enumerate(samples):
                subsets.setdefault(case.subset_name, []).append(index)
            rng = Random(self.sample_seed) if self.sample_seed is not None else None
            indices = []
            for group in subsets.values():
                cap = (
                    int(self.sample_limit * len(group))
                    if isinstance(self.sample_limit, float)
                    else self.sample_limit
                )
                if rng and len(group) > cap:
                    indices.extend(rng.sample(group, cap))
                else:
                    indices.extend(group[:cap])
            samples = [samples[index] for index in sorted(indices)]
        limit = selection.sample_limit
        if limit is None or limit >= len(samples):
            return samples
        if not selection.stratified:
            indices = (
                range(limit)
                if self.sample_seed is None
                else sorted(Random(self.sample_seed).sample(range(len(samples)), limit))
            )
            return [samples[index] for index in indices]

        groups: dict[str, list[int]] = {}
        for index, case in enumerate(samples):
            groups.setdefault(case.subset_name or "", []).append(index)
        total = len(samples)
        counts = {name: divmod(len(indices) * limit, total) for name, indices in groups.items()}
        remaining = limit - sum(count for count, _ in counts.values())
        extra = set(sorted(groups, key=lambda name: (-counts[name][1], name))[:remaining])
        rng = Random(self.sample_seed) if self.sample_seed is not None else None
        chosen = []
        for name in sorted(groups):
            count = counts[name][0] + int(name in extra)
            chosen.extend(rng.sample(groups[name], count) if rng else groups[name][:count])
        return [samples[index] for index in sorted(chosen)]


class PerformancePlan(TestSettings):
    kind: Literal["performance"] = "performance"
    rate_mode: Literal["fixed", "poisson"] = "fixed"
    dataset: PerformanceDataset = "fixed"
    dataset_hub: Literal["modelscope", "huggingface"] = "modelscope"
    prompt: Prompt | None = None
    concurrency: tuple[Annotated[int, Field(ge=1, le=64)], ...] = Field(min_length=1, max_length=8)
    requests_per_level: (
        RequestCount | Annotated[tuple[RequestCount, ...], Field(min_length=1, max_length=8)]
    ) = 20
    warmup_requests: WarmupCount | Annotated[tuple[WarmupCount, ...], Field(min_length=1, max_length=8)] = 1
    request_rate: float | None = Field(default=None, ge=0.01, le=10000)
    min_output_tokens: int | None = Field(default=None, ge=1, le=131072)
    min_prompt_length: int | None = Field(default=None, ge=0, le=131072)
    max_prompt_length: int | None = Field(default=None, ge=1, le=131072)
    tokenizer_path: (
        Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=1024)] | None
    ) = None
    seed: Seed = 42
    temperature: float | None = Field(default=None, ge=0, le=2)
    top_p: float | None = Field(default=None, gt=0, le=1)

    @field_validator("request_rate", mode="before")
    @classmethod
    def normalize_unlimited_rate(cls, value):
        return None if value == -1 else value

    def counts_per_level(self, values: int | tuple[int, ...]) -> tuple[int, ...]:
        counts = (values,) if isinstance(values, int) else values
        return counts * len(self.concurrency) if len(counts) == 1 else counts

    def request_counts(self) -> tuple[int, ...]:
        return self.counts_per_level(self.requests_per_level)

    def warmup_counts(self) -> tuple[int, ...]:
        return self.counts_per_level(self.warmup_requests)

    @model_validator(mode="after")
    def validate_workload(self) -> "PerformancePlan":
        if len(set(self.concurrency)) != len(self.concurrency):
            raise ValueError("Concurrency levels must be unique.")
        counts = self.request_counts()
        if len(counts) != len(self.concurrency):
            raise ValueError("Enter one request count or one count for each concurrency level.")
        if len(self.warmup_counts()) != len(self.concurrency):
            raise ValueError("Enter one warmup count or one count for each concurrency level.")
        if any(count < level for level, count in zip(self.concurrency, counts, strict=True)):
            raise ValueError("Requests per level must be at least as large as its concurrency.")
        if self.dataset in {"fixed", "line_by_line"} and self.prompt is None:
            raise ValueError("Provide the prompt text for the selected dataset mode.")
        if self.dataset == "random" and self.tokenizer_path is None:
            raise ValueError("Random inputs require a tokenizer directory on the ModelCaliper server.")
        if self.min_output_tokens is not None and self.min_output_tokens > self.max_output_tokens:
            raise ValueError("The minimum output length must not exceed the maximum.")
        if self.max_prompt_length is not None and (self.min_prompt_length or 0) > self.max_prompt_length:
            raise ValueError("The minimum input length must not exceed the maximum.")
        if self.dataset == "reference_corpus" and (
            self.max_prompt_length is None or self.max_prompt_length < 128
        ):
            raise ValueError("The reference corpus requires a target input length of at least 128 tokens.")
        return self


TestPlanInput = Annotated[QualityPlan | PerformancePlan, Field(discriminator="kind")]


class SavedTestPlan(Contract):
    id: UUID = Field(default_factory=uuid4)
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    settings: TestPlanInput
    built_in: bool = False
    name_en: str | None = None
    description_zh: str | None = None
    description_en: str | None = None


class QualityTest(QualityPlan):
    deployment_id: UUID


class PerformanceTest(PerformancePlan):
    deployment_id: UUID


TestInput = Annotated[QualityTest | PerformanceTest, Field(discriminator="kind")]


class TestSnapshot(Contract):
    settings: TestInput
    deployment: Deployment
