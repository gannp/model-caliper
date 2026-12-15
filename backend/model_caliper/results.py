from collections import Counter
from datetime import UTC, datetime
from math import ceil
from statistics import mean
from typing import Literal
from uuid import UUID, uuid4

from pydantic import Field

from .datasets import Case, DatasetRef, score
from .models import Contract
from .streaming import Observation
from .test_config import TestSnapshot

Side = Literal["baseline", "candidate", "single"]
RunMode = Literal["quick", "full"]
RunStatus = Literal["running", "completed", "partial", "failed", "interrupted"]


class RunInput(Contract):
    mode: RunMode = "quick"
    request_deadline_s: float = Field(default=60, ge=0.1, le=300)


class RunDataset(Contract):
    dataset: DatasetRef
    sample_count: int


class Run(Contract):
    id: UUID = Field(default_factory=uuid4)
    experiment_id: UUID | None = None
    dataset: DatasetRef | None = None
    datasets: list[RunDataset] = Field(default_factory=list)
    test: TestSnapshot | None = None
    mode: RunMode
    request_deadline_s: float
    status: RunStatus = "running"
    simulated: bool = False
    phase: str = "quality"
    planned_requests: int
    finished_requests: int = 0
    source_run_id: UUID | None = None
    purpose: Literal["standard", "pilot", "rescore", "control"] = "standard"
    diagnostic: bool = False
    reasoning_parameters: dict | None = None
    scoring_errors: int = 0
    skipped_scoring: int = 0
    in_flight: int = 0
    returned: int = 0
    warmups_finished: int = 0
    warmups_planned: int = 0
    current_input_sha256: str | None = None
    writer_backpressure: bool = False
    started_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    finished_at: datetime | None = None
    error: str | None = None


class Evidence(Contract):
    side: Side
    phase: Literal["quality", "performance"]
    case_id: str
    requested_mode: Literal["default", "on", "off"] | None = None
    observation: Observation
    workload: str | None = None
    concurrency: int | None = None
    sequence: int
    score_error: str | None = None
    correct: bool | None = None
    metric_value: float | None = None


class CaseSide(Contract):
    score_error: str | None = None
    observation: Observation
    correct: bool | None
    metric_value: float | None = None


def evaluate_answer(case: Case, observation: Observation | None) -> CaseSide | None:
    if observation is None:
        return None
    correct = score(case, observation.answer) if observation.outcome == "ok" else None
    return CaseSide(observation=observation, correct=correct)


class CaseComparison(Contract):
    case: Case
    baseline: CaseSide | None
    candidate: CaseSide | None


class QualitySummary(Contract):
    total_cases: int
    paired_cases: int
    baseline_scored: int
    candidate_scored: int
    baseline_correct: int
    candidate_correct: int
    regressions: int
    improvements: int
    paired_drop_pp: float | None


def quality_summary(rows: list[CaseComparison]) -> QualitySummary:
    baseline = [row.baseline.correct for row in rows if row.baseline and row.baseline.correct is not None]
    candidate = [row.candidate.correct for row in rows if row.candidate and row.candidate.correct is not None]
    paired = [
        (row.baseline.correct, row.candidate.correct)
        for row in rows
        if row.baseline
        and row.baseline.correct is not None
        and row.candidate
        and row.candidate.correct is not None
    ]
    losses = sum(a and not b for a, b in paired)
    gains = sum(b and not a for a, b in paired)
    return QualitySummary(
        total_cases=len(rows),
        paired_cases=len(paired),
        baseline_scored=len(baseline),
        candidate_scored=len(candidate),
        baseline_correct=sum(baseline),
        candidate_correct=sum(candidate),
        regressions=losses,
        improvements=gains,
        paired_drop_pp=100 * (losses - gains) / len(paired) if paired else None,
    )


def percentile(samples: list[float], quantile: float) -> float | None:
    if not samples:
        return None
    ordered = sorted(samples)
    index = (len(ordered) - 1) * quantile
    lower = int(index)
    remainder = index - lower
    return ordered[lower] + remainder * (ordered[min(lower + 1, len(ordered) - 1)] - ordered[lower])


class Performance(Contract):
    metric_version: Literal["v1", "v2", "v3"] = "v1"
    visible_answers: int | None = None
    completed_answers: int | None = None
    reasoning_requests: int | None = None
    mean_ttft_ms: float | None = None
    mean_tpot_ms: float | None = None
    mean_e2e_ms: float | None = None
    requests_per_s: float | None = None
    total_tokens_per_s: float | None = None
    side: Side
    workload: str
    target_input_tokens: int
    max_output_tokens: int
    concurrency: int
    planned: int
    observed: int
    successful: int
    outcomes: dict[str, int]
    wall_s: float
    success_rate: float
    p95_ttft_ms: float | None
    p95_first_answer_ms: float | None
    p95_e2e_ms: float | None
    p95_tpot_ms: float | None
    usage_covered_successes: int
    mean_prompt_tokens: float | None
    mean_completion_tokens: float | None
    output_tokens_per_s: float | None
    warmup_outcomes: dict[str, int] = Field(default_factory=dict)
    input_sha256: str | None = None
    reference_sizing: Literal["tokenizer", "warmup", "estimate"] | None = None


def performance(
    side: Side,
    workload: str,
    target_input_tokens: int,
    max_output_tokens: int,
    concurrency: int,
    planned: int,
    wall_s: float,
    rows: list[Evidence],
    *,
    standard: bool = False,
) -> Performance:
    results = [row.observation for row in rows]
    accepted = ("ok", "truncated") if standard else ("ok",)
    successes = [result for result in results if result.outcome in accepted]
    usage = [result.usage for result in successes if result.usage is not None]

    def values(field: str) -> list[float]:
        return [getattr(result, field) for result in successes if getattr(result, field) is not None]

    def average(field: str) -> float | None:
        data = values(field)
        return mean(data) if data else None

    def p95(field: str) -> float | None:
        data = values(field)
        if standard and data:
            return sorted(data)[ceil(len(data) * 95 / 100) - 1]
        return percentile(data, 0.95)

    return Performance(
        metric_version="v3" if standard else "v1",
        visible_answers=sum(r.first_answer_ms is not None for r in successes),
        completed_answers=sum(r.outcome == "ok" for r in successes),
        reasoning_requests=sum(r.reasoning_observed for r in successes),
        mean_ttft_ms=average("ttft_ms"),
        mean_tpot_ms=average("tpot_ms"),
        mean_e2e_ms=average("e2e_ms"),
        requests_per_s=len(successes) / wall_s if wall_s > 0 else None,
        total_tokens_per_s=(
            sum(u.prompt_tokens + u.completion_tokens for u in usage) / wall_s
            if usage and len(usage) == len(successes) and wall_s > 0
            else None
        ),
        side=side,
        workload=workload,
        target_input_tokens=target_input_tokens,
        max_output_tokens=max_output_tokens,
        concurrency=concurrency,
        planned=planned,
        observed=len(results),
        successful=len(successes),
        outcomes=dict(Counter(result.outcome for result in results)),
        wall_s=wall_s,
        success_rate=len(successes) / planned,
        p95_ttft_ms=p95("ttft_ms"),
        p95_first_answer_ms=p95("first_answer_ms"),
        p95_e2e_ms=p95("e2e_ms"),
        p95_tpot_ms=p95("tpot_ms"),
        usage_covered_successes=len(usage),
        mean_prompt_tokens=sum(value.prompt_tokens for value in usage) / len(usage) if usage else None,
        mean_completion_tokens=sum(value.completion_tokens for value in usage) / len(usage)
        if usage
        else None,
        output_tokens_per_s=(
            sum(value.completion_tokens for value in usage) / wall_s
            if usage and len(usage) == len(successes) and wall_s > 0
            else None
        ),
    )


class Report(Contract):
    run: Run
    baseline_name: str
    candidate_name: str
    quality: QualitySummary
    cases: list[CaseComparison]
    performance: list[Performance]
    evidence: list[Evidence]
