import csv
import io
from html import escape
from typing import Literal

from .datasets import Dataset
from .models import Contract, Experiment
from .results import (
    CaseComparison,
    Evidence,
    Performance,
    Report,
    Run,
    evaluate_answer,
    quality_summary,
)


class LimitResult(Contract):
    metric: str
    outcome: Literal["passed", "failed", "insufficient"]
    limit: float
    observed: float | None


class EvaluationReport(Report):
    comparison_status: str
    limits: list[LimitResult]


def build_report(
    run: Run,
    experiment: Experiment,
    dataset: Dataset,
    evidence: list[Evidence],
    groups: list[Performance],
) -> EvaluationReport:
    answers = {(row.side, row.case_id): row.observation for row in evidence if row.phase == "quality"}
    cases = [
        CaseComparison(
            case=case,
            baseline=evaluate_answer(case, answers.get(("baseline", case.id))),
            candidate=evaluate_answer(case, answers.get(("candidate", case.id))),
        )
        for case in dataset.cases
    ]
    quality = quality_summary(cases)
    candidate_groups = [group for group in groups if group.side == "candidate"]
    expected_groups = sum(len(workload.concurrency) for workload in experiment.workloads)
    full_groups = len(candidate_groups) == expected_groups and all(
        group.observed == group.planned for group in candidate_groups
    )
    limits = []

    def add(metric: str, limit: float | None, observed: float | None, *, minimum=False) -> None:
        if limit is None:
            return
        outcome = (
            "insufficient"
            if observed is None
            else ("passed" if (observed >= limit if minimum else observed <= limit) else "failed")
        )
        limits.append(LimitResult(metric=metric, outcome=outcome, limit=limit, observed=observed))

    candidate_p95 = [group.p95_first_answer_ms for group in candidate_groups]
    add(
        "quality_drop_pp",
        experiment.limits.max_quality_drop_pp,
        quality.paired_drop_pp if quality.paired_cases == quality.total_cases else None,
    )
    add(
        "p95_first_answer_ms",
        experiment.limits.max_p95_first_answer_ms,
        max(candidate_p95) if full_groups and all(value is not None for value in candidate_p95) else None,
    )
    add(
        "request_success_rate",
        experiment.limits.min_request_success_rate,
        min(group.success_rate for group in candidate_groups) if full_groups else None,
        minimum=True,
    )
    return EvaluationReport(
        run=run,
        comparison_status=experiment.comparison.status,
        limits=limits,
        baseline_name=experiment.baseline.name,
        candidate_name=experiment.candidate.name,
        quality=quality,
        cases=cases,
        performance=groups,
        evidence=evidence,
    )


def result_status(side) -> str:
    if side is None:
        return "未记录"
    if side.correct is None:
        return "未评分 (" + side.observation.outcome + ")"
    return "正确" if side.correct else "错误"


def cell(value, places: int = 2) -> str:
    if value is None:
        return "—"
    if isinstance(value, float):
        return f"{value:.{places}f}"
    return str(value)


def csv_for_cases(report: Report) -> str:
    output = io.StringIO()
    writer = csv.writer(output)
    writer.writerow(("题号", "题目", "参考答案", "基线结果", "基线回答", "候选结果", "候选回答"))

    def safe(text: str) -> str:
        return (
            "'" + text
            if text.lstrip().startswith(("=", "+", "-", "@")) or text.startswith(("\t", "\r", "\n"))
            else text
        )

    for row in report.cases:
        writer.writerow(
            map(
                safe,
                (
                    row.case.id,
                    row.case.prompt,
                    row.case.expected,
                    result_status(row.baseline),
                    row.baseline.observation.answer if row.baseline else "",
                    result_status(row.candidate),
                    row.candidate.observation.answer if row.candidate else "",
                ),
            )
        )
    return "\ufeff" + output.getvalue()


def html_report(report: EvaluationReport) -> str:
    q = report.quality
    note = "模拟兼容接口结果" if report.run.simulated else "已登记 API 端点结果"
    run_labels = {
        "completed": "已完成",
        "partial": "部分完成",
        "failed": "运行失败",
        "interrupted": "已中断",
        "running": "正在执行",
    }
    check_labels = {"passed": "通过", "failed": "未通过", "insufficient": "证据不足"}
    metric_labels = {
        "quality_drop_pp": "量化掉分（百分点）",
        "p95_first_answer_ms": "候选各档最大 P95 首正文（ms）",
        "request_success_rate": "候选最低成功率（0–1）",
    }

    def cells(values) -> str:
        return "".join("<td>" + escape(cell(value)) + "</td>" for value in values)

    def table(headers, rows) -> str:
        return (
            "<table><thead><tr>"
            + "".join("<th>" + escape(title) + "</th>" for title in headers)
            + "</tr></thead><tbody>"
            + "".join("<tr>" + cells(row) + "</tr>" for row in rows)
            + "</tbody></table>"
        )

    perf_table = table(
        (
            "负载",
            "并发",
            "部署",
            "成功/计划",
            "P95 首输出 ms",
            "P95 首正文 ms",
            "P95 完成 ms",
            "P95 TPOT ms",
            "用量覆盖",
            "平均输入",
            "平均输出",
            "输出 tok/s",
            "结果",
        ),
        [
            (
                group.workload,
                group.concurrency,
                "基线" if group.side == "baseline" else "候选",
                f"{group.successful}/{group.planned}",
                group.p95_ttft_ms,
                group.p95_first_answer_ms,
                group.p95_e2e_ms,
                group.p95_tpot_ms,
                f"{group.usage_covered_successes}/{group.successful}",
                group.mean_prompt_tokens,
                group.mean_completion_tokens,
                group.output_tokens_per_s,
                ", ".join(f"{outcome} {count}" for outcome, count in group.outcomes.items()),
            )
            for group in report.performance
        ],
    )
    case_table = table(
        ("题号", "题目", "参考答案", "基线结果", "基线回答", "候选结果", "候选回答"),
        [
            (
                row.case.id,
                row.case.prompt,
                row.case.expected,
                result_status(row.baseline),
                row.baseline.observation.answer if row.baseline else "—",
                result_status(row.candidate),
                row.candidate.observation.answer if row.candidate else "—",
            )
            for row in report.cases
        ],
    )
    checks = (
        table(
            ("指标", "阈值", "观测", "结果"),
            [
                (metric_labels[row.metric], row.limit, row.observed, check_labels[row.outcome])
                for row in report.limits
            ],
        )
        if report.limits
        else "<p>本次计划未配置验收阈值。</p>"
    )
    return f"""<!doctype html>
<html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>ModelCaliper 对照报告</title><style>
body{{max-width:1300px;margin:36px auto;padding:0 24px;background:#f4f6f5;color:#24352f;font:14px system-ui,sans-serif}}
section{{background:white;border:1px solid #dce4df;border-radius:7px;padding:18px;margin:16px 0;overflow:auto}}
h1,h2{{margin:0 0 12px}} small,p{{color:#4e6358}} table{{width:100%;border-collapse:collapse}}
td,th{{border-bottom:1px solid #e4e9e6;text-align:left;vertical-align:top;padding:9px;white-space:pre-wrap;overflow-wrap:anywhere}}
th{{background:#eef4f0}} td{{min-width:55px}}
</style><main>
<h1>ModelCaliper 对照报告</h1><p>{note} · {run_labels[report.run.status]} · {report.run.finished_requests}/{report.run.planned_requests} 请求</p>
<p>{escape(report.baseline_name)} → {escape(report.candidate_name)}</p>
<p>题库 {escape(report.run.dataset.id)} / {escape(report.run.dataset.revision)} · SHA-256 {report.run.dataset.sha256}</p>
<section><h2>能力摘要</h2><p>基线 {q.baseline_correct}/{q.baseline_scored}，候选 {q.candidate_correct}/{q.candidate_scored}。
同题可比 {q.paired_cases}/{q.total_cases}，退化 {q.regressions}，改善 {q.improvements}，配对掉分 {cell(q.paired_drop_pp)} 个百分点。</p></section>
<section><h2>性能对照</h2><p>成功率含所有计划请求。延迟分位和吞吐使用完整、正常结束且有正文的请求。
短长负载由固定文本构造，实际 Token 以服务端用量列为准。用量覆盖不足时整档 tok/s 留空。</p>{perf_table}</section>
<section><h2>逐题结果</h2>{case_table}</section>
<section><h2>阈值检查</h2>{checks}</section>
</main></html>"""
