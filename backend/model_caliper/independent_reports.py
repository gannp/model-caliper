import csv
import io
import json
from html import escape
from statistics import mean
from typing import Literal

from pydantic import Field

from .datasets import BINARY_METRICS, Case
from .models import Contract
from .reports import result_status
from .results import (
    CaseComparison,
    CaseSide,
    Evidence,
    Performance,
    QualitySummary,
    Run,
    RunDataset,
    quality_summary,
)
from .test_config import GENERATION_FIELDS, PerformanceTest, QualityTest


class ScoredCase(Case):
    result: CaseSide | None
    subset: str | None = None
    dataset_index: int = 0


class OutputSummary(Contract):
    truncated: int
    visible: int
    reasoning_observed: int
    usage_covered: int
    completion_tokens: int
    reasoning_tokens: int | None
    thinking_status: str


def summarize_output(run: Run, evidence: list[Evidence]) -> OutputSummary:
    observations = [e.observation for e in evidence]
    usage = [o.usage for o in observations if o.usage is not None]
    observed = sum(o.reasoning_observed or bool(o.usage and o.usage.reasoning_tokens) for o in observations)
    mode = run.test.settings.thinking_mode
    off_conflict = any(e.requested_mode == "off" and e.observation.reasoning_observed for e in evidence)
    if off_conflict or (observed and (mode == "off" or run.test.deployment.thinking_control == "always_off")):
        status = "conflict"
    elif observed:
        status = "observed"
    elif usage and len(usage) == len(observations) and all(u.reasoning_tokens == 0 for u in usage):
        status = "reported_zero"
    else:
        status = "unknown"
    return OutputSummary(
        truncated=sum(o.outcome == "truncated" for o in observations),
        visible=sum(bool(o.answer.strip()) for o in observations),
        reasoning_observed=observed,
        usage_covered=len(usage),
        completion_tokens=sum(u.completion_tokens for u in usage),
        reasoning_tokens=(
            sum(u.reasoning_tokens or 0 for u in usage)
            if usage and all(u.reasoning_tokens is not None for u in usage)
            else None
        ),
        thinking_status=status,
    )


class DatasetScore(RunDataset):
    truncated: int = 0
    scored_cases: int
    correct_cases: int
    metric_name: str | None = None
    metric_mean: float | None = None


class TestReport(Contract):
    run: Run
    output: OutputSummary
    scored_cases: int
    correct_cases: int
    cases: list[ScoredCase]
    performance: list[Performance]
    evidence: list[Evidence]
    datasets: list[DatasetScore] = Field(default_factory=list)
    metric_name: str | None = None
    metric_mean: float | None = None


def build_test_report(
    run: Run,
    samples: list[Case],
    evidence: list[Evidence],
    groups: list[Performance],
) -> TestReport:
    answers = {row.sequence: row for row in evidence if row.phase == "quality"}
    cases = []
    scores = []
    datasets = run.datasets or (
        [RunDataset(dataset=run.dataset, sample_count=len(samples))] if run.dataset else []
    )
    offset = 0
    for index, dataset in enumerate(datasets):
        group = samples[offset : offset + dataset.sample_count]
        metric = next(
            (
                case.primary_metric
                for case in group
                if case.primary_metric and case.primary_metric not in BINARY_METRICS
            ),
            None,
        )
        truncated = 0
        scored = []
        values = []
        for case in group:
            offset += 1
            answer = answers.get(offset)
            result = None
            if answer is not None and answer.case_id == case.id:
                result = CaseSide(
                    observation=answer.observation,
                    correct=answer.correct,
                    metric_value=answer.metric_value,
                    score_error=answer.score_error,
                )
                if answer.observation.outcome == "truncated":
                    truncated += 1
                if answer.correct is not None:
                    scored.append(answer.correct)
                if answer.metric_value is not None:
                    values.append(answer.metric_value)
            cases.append(
                ScoredCase(**case.model_dump(), subset=case.subset_name, dataset_index=index, result=result)
            )
        scores.append(
            DatasetScore(
                **dataset.model_dump(),
                truncated=truncated,
                scored_cases=len(values) if metric else len(scored),
                correct_cases=sum(scored),
                metric_name=metric,
                metric_mean=mean(values) if values else None,
            )
        )
    single = scores[0] if len(scores) == 1 else None
    return TestReport(
        run=run,
        output=summarize_output(run, evidence),
        scored_cases=sum(score.scored_cases for score in scores),
        correct_cases=sum(score.correct_cases for score in scores),
        cases=cases,
        performance=groups,
        evidence=evidence,
        datasets=scores,
        metric_name=single.metric_name if single else None,
        metric_mean=single.metric_mean if single else None,
    )


class ComparedLevel(Contract):
    concurrency: int
    left: Performance
    right: Performance


class ComparedMetric(Contract):
    name: str
    paired_cases: int
    left_mean: float | None
    right_mean: float | None
    difference: float | None


class ComparedCase(CaseComparison):
    dataset_index: int


class DatasetComparison(RunDataset):
    quality: QualitySummary | None = None
    metric: ComparedMetric | None = None


class TestComparison(Contract):
    kind: Literal["quality", "performance"]
    left: Run
    right: Run
    quality: QualitySummary | None = None
    metric: ComparedMetric | None = None
    datasets: list[DatasetComparison] = Field(default_factory=list)
    cases: list[ComparedCase] = Field(default_factory=list)
    levels: list[ComparedLevel] = Field(default_factory=list)
    left_only_levels: list[int] = Field(default_factory=list)
    right_only_levels: list[int] = Field(default_factory=list)


def compare_tests(left: TestReport, right: TestReport) -> TestComparison:
    a, b = left.run.test.settings, right.run.test.settings
    if left.run.id == right.run.id:
        raise ValueError("Choose two different tests.")
    if left.output.thinking_status == "conflict" or right.output.thinking_status == "conflict":
        raise ValueError("Observed reasoning conflicts with the requested mode.")
    if any(r.diagnostic or r.purpose in {"control", "pilot"} for r in (left.run, right.run)):
        raise ValueError("Budget diagnostics cannot be used as formal comparison results.")
    if (
        a.thinking_mode != b.thinking_mode
        or a.reasoning_effort != b.reasoning_effort
        or a.thinking_budget != b.thinking_budget
        or (
            a.thinking_mode == "default"
            and {left.run.test.deployment.thinking_control, right.run.test.deployment.thinking_control}
            == {"always_on", "always_off"}
        )
    ):
        raise ValueError("Use the same thinking strategy and reasoning effort.")
    if a.kind != b.kind:
        raise ValueError("Compare tests of the same kind.")
    if left.run.simulated != right.run.simulated:
        raise ValueError("Simulated results and measured deployments must be compared separately.")

    if isinstance(a, QualityTest) and isinstance(b, QualityTest):
        if not left.datasets or not right.datasets:
            raise ValueError("Both model evaluations must have loaded their dataset.")
        left_refs = [entry.dataset for entry in left.datasets]
        right_refs = [entry.dataset for entry in right.datasets]
        if left_refs != right_refs:
            raise ValueError("Model evaluation requires the same frozen datasets in the same order.")
        params = (
            "system_prompt",
            "max_output_tokens",
            "request_deadline_s",
            "stream",
            "eval_batch_size",
            "repeats",
            *GENERATION_FIELDS,
        )
        left_samples = [row.model_dump(exclude={"result", "subset"}) for row in left.cases]
        right_samples = [row.model_dump(exclude={"result", "subset"}) for row in right.cases]
        if not left_samples or not right_samples:
            raise ValueError("Both model evaluations must have saved samples.")
        if any(getattr(a, key) != getattr(b, key) for key in params) or left_samples != right_samples:
            raise ValueError("Model evaluation requires the same sample selection and generation settings.")
        rows = [
            ComparedCase(
                case=Case.model_validate(left_case.model_dump(exclude={"result", "subset", "dataset_index"})),
                dataset_index=left_case.dataset_index,
                baseline=left_case.result,
                candidate=right_case.result,
            )
            for left_case, right_case in zip(left.cases, right.cases, strict=True)
        ]
        datasets = []
        offset = 0
        for dataset in left.datasets:
            end = offset + dataset.sample_count
            datasets.append(compare_dataset(dataset, rows[offset:end]))
            offset = end
        single = datasets[0] if len(datasets) == 1 else None
        return TestComparison(
            kind="quality",
            left=left.run,
            right=right.run,
            datasets=datasets,
            cases=rows,
            quality=single.quality if single else None,
            metric=single.metric if single else None,
        )

    if not isinstance(a, PerformanceTest) or not isinstance(b, PerformanceTest):
        raise ValueError("Unsupported test kind.")
    params = (
        "dataset",
        "prompt",
        "max_output_tokens",
        "min_output_tokens",
        "request_rate",
        "request_deadline_s",
        "temperature",
        "top_p",
    )
    if a.request_rate is not None and (
        a.rate_mode != b.rate_mode or (a.rate_mode == "poisson" and a.seed != b.seed)
    ):
        raise ValueError("Performance comparison requires the same request scheduling.")
    if any(getattr(a, key) != getattr(b, key) for key in params):
        raise ValueError(
            "Performance comparison requires the same input mode, prompt, output limits, rate, deadline and sampling settings."
        )
    a_groups = {row.concurrency: row for row in left.performance}
    b_groups = {row.concurrency: row for row in right.performance}
    matched = sorted(set(a_groups) & set(b_groups))
    if not matched:
        raise ValueError("The reports have no recorded concurrency level in common.")
    a_warmups = dict(zip(a.concurrency, a.warmup_counts(), strict=True))
    b_warmups = dict(zip(b.concurrency, b.warmup_counts(), strict=True))
    for level in matched:
        left_group, right_group = a_groups[level], b_groups[level]
        if left_group.metric_version != right_group.metric_version:
            raise ValueError("Performance metrics changed. Repeat the earlier test before comparing.")
        if a_warmups[level] != b_warmups[level]:
            raise ValueError(f"Concurrency {level} used different warmup counts.")
        if left_group.planned != right_group.planned:
            raise ValueError(f"Concurrency {level} used different request counts.")
        if (
            left_group.input_sha256
            and right_group.input_sha256
            and left_group.input_sha256 != right_group.input_sha256
        ):
            raise ValueError(f"Concurrency {level} used different request inputs.")
    return TestComparison(
        kind="performance",
        left=left.run,
        right=right.run,
        levels=[ComparedLevel(concurrency=n, left=a_groups[n], right=b_groups[n]) for n in matched],
        left_only_levels=sorted(set(a_groups) - set(b_groups)),
        right_only_levels=sorted(set(b_groups) - set(a_groups)),
    )


def compare_dataset(dataset: DatasetScore, rows: list[ComparedCase]) -> DatasetComparison:
    if dataset.metric_name is None:
        return DatasetComparison(
            dataset=dataset.dataset, sample_count=dataset.sample_count, quality=quality_summary(rows)
        )
    paired = [
        (row.baseline.metric_value, row.candidate.metric_value)
        for row in rows
        if row.baseline
        and row.candidate
        and row.baseline.metric_value is not None
        and row.candidate.metric_value is not None
    ]
    left_mean = mean(a for a, _ in paired) if paired else None
    right_mean = mean(b for _, b in paired) if paired else None
    return DatasetComparison(
        dataset=dataset.dataset,
        sample_count=dataset.sample_count,
        metric=ComparedMetric(
            name=dataset.metric_name,
            paired_cases=len(paired),
            left_mean=left_mean,
            right_mean=right_mean,
            difference=right_mean - left_mean if paired else None,
        ),
    )


def sample_result(result: CaseSide | None, metric: str | None) -> str:
    if result and result.score_error:
        return "评分失败 · " + result.score_error
    if result and result.metric_value is not None:
        return f"{metric} {result.metric_value:.6g}"
    return result_status(result)


def report_table(report: TestReport) -> tuple[list[str], list[list]]:
    if report.run.test.settings.kind == "quality":
        rows = []
        for row in report.cases:
            stats = report.datasets[row.dataset_index]
            dataset = stats.dataset
            rows.append(
                [
                    row.id,
                    row.prompt,
                    row.expected,
                    row.scorer,
                    sample_result(row.result, stats.metric_name),
                    row.result.observation.answer if row.result else "",
                    dataset.id,
                    dataset.revision,
                    dataset.upstream_revision,
                    row.subset,
                ]
            )
        return [
            "题号",
            "题目",
            "参考答案",
            "评分规则",
            "结果",
            "模型回答",
            "题库",
            "题库版本",
            "数据源版本",
            "子集",
        ], rows
    if report.run.purpose == "control" or (report.evidence and not report.performance):
        return ["序号", "模式", "并发", "结果", "HTTP", "思考 Token", "输出 Token", "正文字符"], [
            [
                e.sequence,
                e.requested_mode or report.run.test.settings.thinking_mode,
                e.concurrency,
                e.observation.outcome,
                e.observation.http_status,
                e.observation.usage.reasoning_tokens if e.observation.usage else None,
                e.observation.usage.completion_tokens if e.observation.usage else None,
                len(e.observation.answer),
            ]
            for e in report.evidence
        ]
    return performance_table(report.performance)


def performance_table(groups: list[Performance]) -> tuple[list[str], list[list]]:
    sizing_labels = {"warmup": "预热用量校准", "estimate": "按字符估算", "tokenizer": "本地分词器"}
    return [
        "并发",
        "已记录",
        "成功 / 计划",
        "P95 首输出 ms",
        "P95 首正文 ms",
        "P95 完成 ms",
        "P95 TPOT ms",
        "用量覆盖",
        "平均输入 token",
        "平均输出 token",
        "输出 tok/s",
        "结果分布",
        "预热结果",
        "固定语料目标 token",
        "输入长度计算方式",
        "指标版本",
        "平均首输出 ms",
        "平均完成 ms",
        "平均 TPOT ms",
        "请求/秒",
        "总 tok/s",
        "有正文",
        "正常完成",
        "观察到思考",
    ], [
        [
            g.concurrency,
            g.observed,
            f"{g.successful}/{g.planned}",
            g.p95_ttft_ms,
            g.p95_first_answer_ms,
            g.p95_e2e_ms,
            g.p95_tpot_ms,
            f"{g.usage_covered_successes}/{g.successful}",
            g.mean_prompt_tokens,
            g.mean_completion_tokens,
            g.output_tokens_per_s,
            json.dumps(g.outcomes, ensure_ascii=False),
            json.dumps(g.warmup_outcomes, ensure_ascii=False),
            g.target_input_tokens if g.workload == "reference_corpus" else None,
            sizing_labels.get(g.reference_sizing),
            g.metric_version,
            g.mean_ttft_ms,
            g.mean_e2e_ms,
            g.mean_tpot_ms,
            g.requests_per_s,
            g.total_tokens_per_s,
            g.visible_answers,
            g.completed_answers,
            g.reasoning_requests,
        ]
        for g in groups
    ]


def test_csv(report: TestReport) -> str:
    columns, rows = report_table(report)
    output = io.StringIO()
    writer = csv.writer(output)
    writer.writerow(columns)

    def safe(value):
        if isinstance(value, str) and (
            value.lstrip().startswith(("=", "+", "-", "@")) or value.startswith(("\t", "\r", "\n"))
        ):
            return "'" + value
        return value

    writer.writerows([safe(value) for value in row] for row in rows)
    return "\ufeff" + output.getvalue()


def test_html(report: TestReport) -> str:
    status = {
        "running": "执行中",
        "completed": "已完成",
        "partial": "部分完成",
        "failed": "失败",
        "interrupted": "已中断",
    }[report.run.status]
    kind = "模型评估" if report.run.test.settings.kind == "quality" else "性能测试"
    stats = f" · 正确 {report.correct_cases}/{report.scored_cases}" if len(report.datasets) == 1 else ""
    if report.metric_name:
        average = f"{report.metric_mean:.6g}" if report.metric_mean is not None else "—"
        stats = f" · 平均 {report.metric_name} {average} · 已评分 {report.scored_cases}"
    source = "模拟接口" if report.run.simulated else "部署端点"
    subtitle = (
        f"{kind} · {report.run.test.deployment.name} · {status} · {source} · "
        f"{report.run.finished_requests}/{report.run.planned_requests}{stats}"
    )
    output = report.output
    notes = [
        subtitle,
        f"思考模式 {report.run.test.settings.thinking_mode} · 观察到思考 {output.reasoning_observed} "
        f"· 有正文 {output.visible} · 截断 {output.truncated} · 用量覆盖 {output.usage_covered}/{len(report.evidence)}",
    ]
    if output.thinking_status == "conflict":
        notes.append("请求关闭思考后仍观察到思考，控制方式可能未生效。")
    if report.run.reasoning_parameters is not None:
        notes.append("思考请求字段 " + json.dumps(report.run.reasoning_parameters, ensure_ascii=False))
    if report.run.purpose == "control":
        notes.append("开关验证，不计入性能档位。")
    elif report.run.diagnostic or report.run.purpose == "pilot":
        notes.append("仅用于预算诊断，不参与正式能力对比。")
    if report.run.error:
        notes.append(report.run.error)
    for group in report.datasets:
        notes.append(dataset_note(group))
        notes.append(f"评分覆盖 {group.scored_cases}/{group.sample_count} · 截断 {group.truncated}")
        if group.metric_name and group.metric_mean is not None:
            notes.append(f"{group.metric_name} 均值 {group.metric_mean:.6g} · 已评分 {group.scored_cases}")
        elif group.metric_name is None:
            notes.append(f"正确 {group.correct_cases}/{group.scored_cases}")
    spec = report.run.test.settings
    if isinstance(spec, QualityTest):
        for selection in spec.dataset_selections():
            notes.append(
                f"{selection.dataset_id} / {selection.dataset_revision} 子集 "
                + (", ".join(selection.subsets) or "全部")
            )
        generation = spec.model_dump(
            include={
                *GENERATION_FIELDS,
                "max_output_tokens",
                "request_deadline_s",
                "limit_scope",
                "sample_limit",
                "sample_seed",
                "repeats",
                "stream",
                "eval_batch_size",
            },
            exclude_none=True,
        )
        notes.append("推理参数 " + json.dumps(generation, ensure_ascii=False))
    return html_table(report.run.test.settings.name, notes, *report_table(report))


def dataset_note(group: RunDataset) -> str:
    dataset = group.dataset
    upstream = f" · 数据源版本 {dataset.upstream_revision}" if dataset.upstream_revision else ""
    return f"题库 {dataset.id} / {dataset.revision} · 实际选中 {group.sample_count} 题 · SHA-256 {dataset.sha256}{upstream}"


def comparison_html(result: TestComparison) -> str:
    left, right = result.left.test, result.right.test
    source = "模拟接口" if result.left.simulated else "部署端点"
    notes = [
        f"左侧 {left.settings.name}（{left.deployment.name}） · 右侧 {right.settings.name}（{right.deployment.name}） · {source}"
    ]
    if result.kind == "quality":
        for group in result.datasets:
            notes.append(dataset_note(group))
            q, metric = group.quality, group.metric
            if q is not None:
                notes.append(
                    f"左侧正确 {q.baseline_correct}/{q.baseline_scored} · 右侧正确 {q.candidate_correct}/{q.candidate_scored} · "
                    f"可配对 {q.paired_cases}/{q.total_cases} · 由对变错 {q.regressions} · 由错变对 {q.improvements}"
                )
            if metric is not None:
                left_value = "—" if metric.left_mean is None else f"{metric.left_mean:.6g}"
                right_value = "—" if metric.right_mean is None else f"{metric.right_mean:.6g}"
                notes.append(
                    f"配对样本 {metric.paired_cases} 道 · {metric.name} 左侧均值 {left_value} · 右侧均值 {right_value}"
                )
        rows = []
        for row in result.cases:
            group = result.datasets[row.dataset_index]
            name = group.metric.name if group.metric else None
            rows.append(
                [
                    f"{group.dataset.id} / {group.dataset.revision}",
                    row.case.id,
                    row.case.prompt,
                    row.case.expected,
                    sample_result(row.baseline, name),
                    row.baseline.observation.answer if row.baseline else "",
                    sample_result(row.candidate, name),
                    row.candidate.observation.answer if row.candidate else "",
                ]
            )
        return html_table(
            "模型评估对比",
            notes,
            ["题库", "题号", "题目", "参考答案", "左侧结果", "左侧回答", "右侧结果", "右侧回答"],
            rows,
        )
    left_labels = ", ".join(map(str, result.left_only_levels)) or "—"
    right_labels = ", ".join(map(str, result.right_only_levels)) or "—"
    notes.append(f"仅左侧档位 {left_labels} · 仅右侧档位 {right_labels}")
    columns, rows = performance_table(
        [group for level in result.levels for group in (level.left, level.right)]
    )
    return html_table(
        "性能测试对比",
        notes,
        ["运行", *columns],
        [["左侧" if index % 2 == 0 else "右侧", *row] for index, row in enumerate(rows)],
    )


def html_table(title: str, notes: list[str], columns: list[str], rows: list[list]) -> str:
    head = "".join("<th>" + escape(item) + "</th>" for item in columns)
    body = []
    for row in rows:
        cells = [
            "—" if value is None else f"{value:.2f}" if isinstance(value, float) else str(value)
            for value in row
        ]
        body.append("<tr>" + "".join("<td>" + escape(item) + "</td>" for item in cells) + "</tr>")
    summary = "".join("<p>" + escape(note) + "</p>" for note in notes)
    return f"""<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>{escape(title)}</title>
<style>body{{font:14px system-ui,sans-serif;margin:32px;color:#233a30}}table{{width:100%;border-collapse:collapse}}th,td{{border-bottom:1px solid #dce2df;text-align:left;padding:8px;white-space:pre-wrap;overflow-wrap:anywhere}}th{{background:#eef4f0}}.table{{overflow:auto}}</style>
<h1>{escape(title)}</h1>{summary}
<div class="table"><table><thead><tr>{head}</tr></thead><tbody>{"".join(body)}</tbody></table></div></html>"""
