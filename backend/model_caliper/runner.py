import asyncio
import logging
import sqlite3
from collections import Counter
from contextlib import suppress
from dataclasses import dataclass
from datetime import UTC, datetime
from random import Random
from time import perf_counter
from uuid import UUID

import httpx2 as httpx
from pydantic import ValidationError

from .dataset_cache import DatasetCache
from .datasets import BINARY_METRICS, MAX_DATASET_CASES, Case, Dataset, DatasetRef, score
from .evalscope_bridge import OfficialBenchmark, load_benchmark, official_value, require_evalscope
from .humaneval import prepare_sandbox
from .models import Deployment, Experiment, Workload
from .performance_workload import Chat, estimated_reference_messages, prepare_load_inputs, prompt_digest
from .results import Evidence, Performance, Run, RunDataset, RunInput, Side, performance
from .store import Store
from .streaming import measure, reasoning_fields
from .test_config import (
    GENERATION_FIELDS,
    PERFORMANCE_NATURAL_DATASETS,
    PerformanceTest,
    QualityTest,
    TestInput,
    TestSnapshot,
)

log = logging.getLogger(__name__)
Arms = tuple[tuple[Side, Deployment], ...]
DatasetSources = tuple[Dataset | OfficialBenchmark, ...]


@dataclass
class Frozen:
    cases: list[Case]
    datasets: list[RunDataset]
    previous: dict[int, Evidence] | None = None


class RunBusy(ValueError):
    pass


class LeaseLost(RuntimeError):
    pass


async def wait_until(deadline: float) -> None:
    # Event loop timers can wake up early, particularly on Windows.
    while (remaining := deadline - perf_counter()) > 0:
        await asyncio.sleep(remaining)


def dispatch_offsets(count: int, rate: float, seed: int) -> list[float]:
    """Single-turn closed-loop pacing, normalized to the target request window."""
    rng = Random(seed)
    delays = []
    elapsed = 0.0
    for _ in range(count):
        elapsed += rng.expovariate(rate)
        delays.append(elapsed)
    return [delay * (count / rate) / elapsed for delay in delays] if elapsed else delays


def request_count(workload: Workload, concurrency: int, mode: str) -> int:
    if mode == "full":
        return workload.requests_per_level
    return min(workload.requests_per_level, max(4, concurrency))


def performance_prompt(case_prompt: str, workload: Workload, sequence: int) -> str:
    text = " Reference: notes for a neutral measurement task. Please use the instructions below."
    prefix = text * max(1, workload.target_input_tokens // 16)
    return f"Sample {sequence + 1}.\n{prefix}\n\n{case_prompt}"


class Runner:
    def __init__(self, store: Store, dataset_cache: DatasetCache | None = None):
        self.store = store
        self.dataset_cache = dataset_cache or DatasetCache()
        self.tasks: set[asyncio.Task] = set()
        self.live: dict[UUID, Run] = {}
        self.write_failures: set[UUID] = set()

    def progress(self, run: Run) -> Run:
        if run.id in self.write_failures:
            if run.status == "running":
                run.status, run.phase, run.in_flight = "failed", "finished", 0
                run.error = f"Database finalization failed. Check disk space and permissions. Run {run.id}"
            else:
                self.write_failures.discard(run.id)
        current = self.live.get(run.id)
        if run.status == "running" and current:
            for key in ("in_flight", "returned", "warmups_finished", "writer_backpressure"):
                setattr(run, key, getattr(current, key))
        return run

    def start(self, experiment: Experiment, dataset: Dataset, options: RunInput) -> Run:
        perf_count = sum(
            request_count(workload, concurrency, options.mode)
            for workload in experiment.workloads
            for concurrency in workload.concurrency
        )
        arms: Arms = (("baseline", experiment.baseline), ("candidate", experiment.candidate))
        run = Run(
            experiment_id=experiment.id,
            dataset=DatasetRef.from_dataset(dataset),
            mode=options.mode,
            request_deadline_s=options.request_deadline_s,
            planned_requests=2 * (len(dataset.cases) + perf_count),
            simulated=experiment.baseline.simulated or experiment.candidate.simulated,
        )
        return self.launch(run, arms, dataset, experiment)

    def start_control(self, deployment: Deployment) -> Run:
        if deployment.thinking_control not in {"template", "top_level"}:
            raise ValueError("Set the endpoint's thinking control before testing the switch.")
        test = PerformanceTest(
            name="思考开关验证",
            deployment_id=deployment.id,
            dataset="line_by_line",
            prompt="只输出结果数字，17 乘以 6 等于多少？\n请只回复英文单词 blue。",
            max_output_tokens=1024,
            temperature=0,
            request_deadline_s=90,
            concurrency=(1,),
            warmup_requests=0,
            requests_per_level=6,
        )
        return self.start_test(test, deployment, (), control=True)

    def start_test(
        self,
        test: TestInput,
        deployment: Deployment,
        sources: DatasetSources,
        *,
        frozen: Frozen | None = None,
        origin: Run | None = None,
        control: bool = False,
    ) -> Run:
        parameters = reasoning_fields(
            deployment, test.thinking_mode, test.thinking_budget, test.reasoning_effort
        )
        if test.max_output_tokens is not None:
            if deployment.output_limit and test.max_output_tokens > deployment.output_limit:
                raise ValueError("Output exceeds the configured model output limit.")
            target = (
                test.max_prompt_length
                if isinstance(test, PerformanceTest) and test.dataset == "reference_corpus"
                else 0
            )
            if (
                deployment.context_window
                and test.max_output_tokens + (target or 1) > deployment.context_window
            ):
                raise ValueError("Insufficient context for the selected output budget.")
            if test.thinking_budget and test.thinking_budget >= test.max_output_tokens:
                raise ValueError("Reserve output tokens for a visible answer.")
        preparing = any(isinstance(source, OfficialBenchmark) for source in sources)
        if frozen is not None:
            planned = len(frozen.cases)
        elif isinstance(test, QualityTest):
            count = 0
            for selection, source in zip(test.dataset_selections(), sources, strict=True):
                available = (
                    len(source.cases)
                    if isinstance(source, Dataset)
                    else min(source.case_count, MAX_DATASET_CASES)
                )
                count += min(available, selection.sample_limit or available)
            # The exact subset sizes are known after the frozen datasets are loaded.
            planned = (
                min(count, test.sample_limit or count) if test.limit_scope == "total" else count
            ) * test.repeats
        else:
            planned = sum(test.request_counts())
        phase = "loading_dataset" if preparing else test.kind
        if isinstance(test, PerformanceTest) and test.dataset != "fixed":
            phase = "loading_workload"
        dataset = sources[0] if len(sources) == 1 and isinstance(sources[0], Dataset) else None
        run = Run(
            test=TestSnapshot(settings=test, deployment=deployment),
            dataset=DatasetRef.from_dataset(dataset) if dataset else None,
            mode="full",
            request_deadline_s=test.request_deadline_s,
            planned_requests=planned,
            simulated=deployment.simulated,
            phase=phase,
        )
        if isinstance(test, PerformanceTest):
            run.warmups_planned = sum(test.warmup_counts())
        run.reasoning_parameters = parameters
        if control:
            run.purpose, run.diagnostic = "control", True
            run.reasoning_parameters = {
                mode: reasoning_fields(deployment, mode, None, None) for mode in ("default", "on", "off")
            }
        if frozen and origin:
            run.source_run_id = origin.id
            run.diagnostic = frozen.previous is None or origin.diagnostic or origin.purpose == "pilot"
            run.purpose = "rescore" if frozen.previous is not None else "pilot"
            run.planned_requests = len(frozen.cases)
        return self.launch(run, (("single", deployment),), None, sources=sources, frozen=frozen)

    def repeat_frozen(
        self,
        origin: Run,
        *,
        deployment: Deployment | None = None,
        tokens: int | None = None,
        thinking_mode: str = "default",
        selection: str = "sample",
    ) -> Run:
        """A diagnostic run or a score-only revision. Never edit historical evidence."""
        if origin.status == "running" or not origin.test or not isinstance(origin.test.settings, QualityTest):
            raise ValueError("Select a finished model evaluation.")
        cases = self.store.run_samples(origin.id)
        if not cases or sum(d.sample_count for d in origin.datasets) != len(cases):
            raise ValueError("Frozen samples unavailable.")
        evidence, _ = self.store.run_evidence(origin.id)
        rows = {e.sequence: e for e in evidence}
        test = origin.test.settings
        if deployment is None:
            if not any(e.score_error for e in evidence):
                raise ValueError("No failed scores to reassess.")
            updated = test.model_copy(update={"name": ("重评 · " + test.name)[:160], "strict_scoring": False})
            return self.start_test(
                updated,
                origin.test.deployment,
                (),
                origin=origin,
                frozen=Frozen(cases, origin.datasets, rows),
            )
        selected, datasets = [], []
        offset = 0
        for ref in origin.datasets:
            ids = range(offset + 1, offset + ref.sample_count + 1)
            ok = [i for i in ids if i in rows and rows[i].observation.outcome == "ok"]
            capped = [i for i in ids if i in rows and rows[i].observation.outcome == "truncated"]
            capped.sort(key=lambda i: not bool(rows[i].observation.answer.strip()))
            if selection == "capped":
                chosen = capped
            else:
                chosen = (ok[:1] + capped[:2] + ok[1:] + capped[2:])[:3]
            selected.extend(cases[i - 1] for i in chosen)
            datasets.append(ref.model_copy(update={"sample_count": len(chosen)}))
            offset += ref.sample_count
        if not selected or len(selected) > 60:
            raise ValueError("Diagnostic selection must contain between 1 and 60 samples.")
        updated = QualityTest.model_validate(
            {
                **test.model_dump(),
                "deployment_id": deployment.id,
                "eval_batch_size": 1,
                "stream": True,
                "max_output_tokens": tokens,
                "thinking_mode": thinking_mode,
                "reasoning_effort": None if thinking_mode == "off" else test.reasoning_effort,
                "thinking_budget": None if thinking_mode == "off" else test.thinking_budget,
                "name": f"预算试测 · {tokens} · {len(selected)}",
                "strict_scoring": False,
            }
        )
        return self.start_test(updated, deployment, (), origin=origin, frozen=Frozen(selected, datasets))

    def launch(
        self,
        run: Run,
        arms: Arms,
        dataset: Dataset | None,
        experiment: Experiment | None = None,
        *,
        sources: DatasetSources = (),
        frozen: Frozen | None = None,
    ) -> Run:
        candidates = (*sources, dataset) if dataset is not None else sources
        if any(
            isinstance(source, OfficialBenchmark)
            or any(case.scorer.startswith("evalscope-") for case in source.cases)
            for source in candidates
        ):
            require_evalscope()
        keys = (
            {}
            if frozen and frozen.previous is not None
            else {side: self.store.api_key_for(deployment) for side, deployment in arms}
        )
        if not self.store.start_run(run):
            raise RunBusy("Another test is running. Wait before starting another test.")
        self.live[run.id] = run
        task = asyncio.create_task(self.execute(run, arms, dataset, keys, experiment, sources, frozen))
        task.add_done_callback(lambda _: self.live.pop(run.id, None))
        self.tasks.add(task)
        task.add_done_callback(self.tasks.discard)
        return run

    async def shutdown(self) -> None:
        pending = list(self.tasks)
        for task in pending:
            task.cancel()
        if pending:
            await asyncio.gather(*pending, return_exceptions=True)

    async def prepare_quality(
        self,
        settings: QualityTest,
        sources: DatasetSources,
    ) -> tuple[list[RunDataset], list[Case]]:
        refs = []
        candidates = []
        for index, (selection, source) in enumerate(zip(settings.dataset_selections(), sources, strict=True)):
            if isinstance(source, Dataset):
                dataset = source
            else:
                try:
                    dataset = await asyncio.to_thread(self.dataset_cache.prepare, source, load_benchmark)
                except ValidationError as exc:
                    raise ValueError(f"题库 {source.title} 的数据格式与评测适配器不匹配。") from exc
            refs.append(DatasetRef.from_dataset(dataset))
            candidates.extend((index, case) for case in settings.dataset_samples(selection, dataset.cases))
        sampled = [item for item in settings.take_samples(candidates) for _ in range(settings.repeats)]
        if not sampled:
            raise ValueError("没有选中可评估的样本。请提高抽样比例或使用整数上限。")
        counts = Counter(index for index, _ in sampled)
        return (
            [RunDataset(dataset=ref, sample_count=counts[index]) for index, ref in enumerate(refs)],
            [case for _, case in sampled],
        )

    async def execute(
        self,
        run: Run,
        arms: Arms,
        dataset: Dataset | None,
        keys: dict,
        experiment: Experiment | None,
        sources: DatasetSources,
        frozen: Frozen | None = None,
    ) -> None:
        async def heartbeat() -> None:
            while True:
                await asyncio.sleep(7)
                try:
                    alive = self.store.heartbeat(run.id)
                except sqlite3.Error:
                    run.error = f"Database heartbeat failed. Check disk space and permissions. Run {run.id}"
                    log.error("Cannot update heartbeat run=%s", run.id)
                    alive = False
                if not alive:
                    if owner is not None:
                        owner.cancel()
                    return

        owner = asyncio.current_task()
        heartbeat_task = asyncio.create_task(heartbeat())
        settings = run.test.settings if run.test else None
        generation = (
            settings.model_dump(include=set(GENERATION_FIELDS), exclude_none=True)
            if isinstance(settings, QualityTest)
            else {}
        )
        cases = dataset.cases if dataset else []
        workloads = experiment.workloads if experiment else []
        load_inputs: list[Chat] = []
        reference_sizing = None
        warmups_by_level: dict[int, int] = {}
        if isinstance(settings, PerformanceTest):
            if settings.dataset == "reference_corpus":
                reference_sizing = "tokenizer" if settings.tokenizer_path else "estimate"
            generation = settings.model_dump(
                include={"temperature", "top_p", "thinking_mode", "reasoning_effort", "thinking_budget"},
                exclude_none=True,
            )
            warmups_by_level = dict(zip(settings.concurrency, settings.warmup_counts(), strict=True))
            workloads = [
                Workload(
                    name="prompt" if settings.dataset == "fixed" else settings.dataset,
                    target_input_tokens=(settings.max_prompt_length or 0)
                    if settings.dataset == "reference_corpus"
                    else 0,
                    max_output_tokens=settings.max_output_tokens,
                    concurrency=(level,),
                    requests_per_level=count,
                )
                for level, count in zip(settings.concurrency, settings.request_counts(), strict=True)
            ]
        had_failures = False
        sequence = 0

        def commit(
            evidence: list[Evidence],
            group: Performance | None = None,
            *,
            samples: list[Case] | None = None,
        ) -> None:
            nonlocal had_failures
            next_count = run.finished_requests + len(evidence)
            updated = run.model_copy(update={"finished_requests": next_count})
            if not self.store.record(updated, evidence, group, samples=samples):
                raise LeaseLost()
            run.finished_requests = next_count
            accepted = ("ok", "truncated") if isinstance(settings, PerformanceTest) else ("ok",)
            had_failures |= any(row.observation.outcome not in accepted for row in evidence)

        async def send(
            side: Side,
            deployment: Deployment,
            prompt: str | Chat,
            tokens: int | None,
            system_prompt: str | None = None,
            *,
            min_tokens: int | None = None,
        ):
            return await measure(
                client,
                deployment,
                prompt,
                tokens,
                run.request_deadline_s,
                keys.get(side),
                system_prompt=(settings.system_prompt or system_prompt)
                if isinstance(settings, QualityTest)
                else system_prompt,
                min_tokens=min_tokens,
                stream=settings.stream if isinstance(settings, QualityTest) else True,
                performance_mode=isinstance(settings, PerformanceTest),
                **generation,
            )

        def check_auth(observation):
            if observation.http_status in (401, 403):
                run.error = "Authentication failed. Check the API key and model permissions."
                raise ValueError("authentication")

        async def measure_group(
            workload: Workload,
            concurrency: int,
            side: Side,
            deployment: Deployment,
        ) -> None:
            nonlocal sequence, load_inputs, reference_sizing
            planned = request_count(workload, concurrency, run.mode)
            run.phase = f"{workload.name} / C{concurrency} / {side}"
            commit([])
            warmup_outcomes = Counter()
            calibration_prompts = []
            warmup_prompts = []
            warmup_tokens = workload.max_output_tokens
            min_tokens = None
            warmup_min_tokens = None
            rate = None
            input_sha256 = None
            if isinstance(settings, PerformanceTest):
                warmups = warmups_by_level[concurrency]
                min_tokens = settings.min_output_tokens
                if settings.dataset in PERFORMANCE_NATURAL_DATASETS:
                    warmup_prompts = [[{"role": "user", "content": "请只回复：就绪"}]] * warmups
                    warmup_tokens = 32
                    prompts = load_inputs[:planned]
                elif settings.dataset == "reference_corpus":
                    # Use the first scheduled warm-up once, then freeze the same measured inputs across levels.
                    if reference_sizing == "estimate" and workload is workloads[0] and warmups:
                        calibration = load_inputs[-warmups]
                        calibration_prompts.append(calibration)
                        result = await send(
                            side, deployment, calibration, warmup_tokens, min_tokens=min_tokens
                        )
                        warmup_outcomes[result.outcome] += 1
                        run.warmups_finished += 1
                        check_auth(result)
                        warmups -= 1
                        if result.usage and result.usage.prompt_tokens > 0:
                            load_inputs = await asyncio.to_thread(
                                estimated_reference_messages,
                                workload.target_input_tokens,
                                len(load_inputs),
                                result.usage.prompt_tokens,
                            )
                            reference_sizing = "warmup"
                    warmup_prompts = load_inputs[-warmups:] if warmups else []
                    prompts = load_inputs[:planned]
                    warmup_min_tokens = min_tokens
                else:
                    warmup_prompts = load_inputs[:warmups]
                    prompts = load_inputs[warmups : warmups + planned]
                    warmup_min_tokens = min_tokens
                requests = [(f"prompt-{index + 1}", prompt) for index, prompt in enumerate(prompts)]
                input_sha256 = prompt_digest(calibration_prompts + warmup_prompts + prompts)
                rate = settings.request_rate
            else:
                requests = [
                    (
                        cases[index % len(cases)].id,
                        performance_prompt(cases[index % len(cases)].prompt, workload, index),
                    )
                    for index in range(planned)
                ]
            for prompt in warmup_prompts:
                result = await send(side, deployment, prompt, warmup_tokens, min_tokens=warmup_min_tokens)
                warmup_outcomes[result.outcome] += 1
                run.warmups_finished += 1
                check_auth(result)

            run.current_input_sha256 = input_sha256
            commit([])
            semaphore = asyncio.Semaphore(concurrency)
            group = {}
            # A single consumer persists completions in arrival order. Sequence is submission order.
            queue: asyncio.Queue[Evidence] = asyncio.Queue(maxsize=max(8, concurrency * 2))

            async def persist() -> None:
                nonlocal had_failures
                count = 0
                while count < planned:
                    # Never delay a completion to fill a batch. Drain only rows already waiting.
                    ready = [await queue.get()]
                    ready.extend(queue.get_nowait() for _ in range(min(15, queue.qsize())))
                    count += len(ready)
                    updated = run.model_copy(update={"finished_requests": sequence + count})
                    write = asyncio.create_task(asyncio.to_thread(self.store.record, updated, ready))
                    try:
                        saved = await asyncio.shield(write)
                    except asyncio.CancelledError:
                        # A running SQLite transaction must settle before finalizing the run.
                        if await write:
                            run.finished_requests = updated.finished_requests
                        raise
                    if not saved:
                        raise LeaseLost()
                    run.finished_requests = updated.finished_requests
                    accepted = ("ok", "truncated") if isinstance(settings, PerformanceTest) else ("ok",)
                    for row in ready:
                        check_auth(row.observation)
                        had_failures |= row.observation.outcome not in accepted

            pace_lock = asyncio.Lock()
            next_request = 0.0
            offsets = (
                dispatch_offsets(planned, rate, settings.seed)
                if rate and isinstance(settings, PerformanceTest) and settings.rate_mode == "poisson"
                else []
            )
            spans = []
            auth_failed = asyncio.Event()

            async def call(index, case_id, prompt):
                nonlocal next_request
                if offsets:
                    await wait_until(started + offsets[index])
                async with semaphore:
                    if rate is not None and not offsets:
                        async with pace_lock:
                            await wait_until(next_request)
                            next_request = perf_counter() + 1 / rate
                    if auth_failed.is_set():
                        return
                    run.in_flight += 1
                    sent = perf_counter()
                    try:
                        observation = await send(
                            side, deployment, prompt, workload.max_output_tokens, min_tokens=min_tokens
                        )
                    finally:
                        run.in_flight -= 1
                    run.returned += 1
                    if observation.http_status in (401, 403):
                        auth_failed.set()
                    spans.append((sent, sent + observation.e2e_ms / 1000))
                    group[index] = Evidence(
                        side=side,
                        phase="performance",
                        case_id=case_id,
                        observation=observation,
                        sequence=sequence + index + 1,
                        workload=workload.name,
                        concurrency=concurrency,
                    )

                    if queue.full():
                        run.writer_backpressure = True
                    await queue.put(group[index])

            started = perf_counter()
            async with asyncio.TaskGroup() as batch:
                batch.create_task(persist())
                for index, (case_id, prompt) in enumerate(requests):
                    batch.create_task(call(index, case_id, prompt))
            observed = [group[index] for index in sorted(group)]
            wall_s = max(end for _, end in spans) - min(start for start, _ in spans)
            metric = performance(
                side,
                workload.name,
                workload.target_input_tokens,
                workload.max_output_tokens,
                concurrency,
                planned,
                wall_s,
                observed,
                standard=isinstance(settings, PerformanceTest),
            )
            metric.warmup_outcomes = dict(warmup_outcomes)
            metric.input_sha256 = input_sha256
            metric.reference_sizing = reference_sizing
            run.current_input_sha256 = None
            commit([], metric)
            sequence += planned

        try:
            if isinstance(settings, QualityTest):
                try:
                    if frozen:
                        run.datasets, cases = frozen.datasets, frozen.cases
                    else:
                        run.datasets, cases = await self.prepare_quality(settings, sources)
                    if any(case.scorer == "evalscope-humaneval" for case in cases):
                        run.phase = "HumanEval · Python sandbox"
                        commit([])
                        await asyncio.to_thread(prepare_sandbox)
                except ValueError as exc:
                    run.error = str(exc)
                    raise
                if len(run.datasets) == 1:
                    run.dataset = run.datasets[0].dataset
                run.phase = "rescore" if run.purpose == "rescore" else "quality"
                run.planned_requests = len(cases)
                commit([], samples=cases)
            if isinstance(settings, PerformanceTest) and run.purpose != "control":
                try:
                    load_inputs = await asyncio.to_thread(prepare_load_inputs, settings)
                except (ValueError, FileNotFoundError) as exc:
                    run.error = str(exc)
                    raise

            timeout = httpx.Timeout(None, connect=min(run.request_deadline_s, 10))
            overall_timeout = (
                None if isinstance(settings, QualityTest) else max(1800, 6 * run.request_deadline_s)
            )
            async with (
                asyncio.timeout(overall_timeout),
                httpx.AsyncClient(timeout=timeout, trust_env=False) as client,
            ):
                if run.purpose == "control":
                    side, deployment = arms[0]
                    run.phase = "control"
                    commit([])
                    for mode in ("default", "on", "off"):
                        generation["thinking_mode"] = mode
                        for number, prompt in enumerate(settings.prompt.splitlines(), 1):
                            run.in_flight = 1
                            observation = await send(side, deployment, prompt, settings.max_output_tokens)
                            run.in_flight = 0
                            run.returned += 1
                            commit(
                                [
                                    Evidence(
                                        side=side,
                                        phase="performance",
                                        sequence=run.returned,
                                        case_id=f"{mode}-{number}",
                                        requested_mode=mode,
                                        observation=observation,
                                        concurrency=1,
                                    )
                                ]
                            )
                            if observation.outcome != "ok":
                                run.error = (
                                    f"Thinking probe stopped at {mode}-{number}: {observation.outcome}."
                                )
                                raise ValueError("probe failed")
                    workloads = []
                if cases:
                    tokens = (
                        settings.max_output_tokens
                        if isinstance(settings, QualityTest)
                        else experiment.quality_max_output_tokens
                    )
                    width = settings.eval_batch_size if isinstance(settings, QualityTest) else 1
                    jobs = iter(enumerate(((case, side, model) for case in cases for side, model in arms), 1))
                    # Parallelize HTTP only. Scorers share cached adapters and must stay serialized.
                    scoring = asyncio.Lock()

                    dataset_indices = [
                        i for i, ref in enumerate(run.datasets) for _ in range(ref.sample_count)
                    ]
                    failures = Counter()
                    error_types = {}
                    disabled = set()

                    async def evaluate() -> None:
                        nonlocal had_failures
                        for order, (case, side, deployment) in jobs:
                            index = dataset_indices[order - 1] if dataset_indices else 0
                            if frozen and frozen.previous is not None:
                                original = frozen.previous.get(order)
                                if not original:
                                    run.skipped_scoring += 1
                                    had_failures = True
                                    continue
                                if not original.score_error:
                                    commit([original])
                                    continue
                                observation = original.observation
                            else:
                                if index in disabled:
                                    run.skipped_scoring += 1
                                    continue
                                run.in_flight += 1
                                try:
                                    observation = await send(
                                        side, deployment, case.prompt, tokens, case.system_prompt
                                    )
                                finally:
                                    run.in_flight -= 1
                                run.returned += 1
                            row = Evidence(
                                side=side,
                                phase="quality",
                                case_id=case.id,
                                observation=observation,
                                sequence=order,
                            )
                            if observation.outcome != "ok":
                                commit([row])
                                check_auth(observation)
                                if run.purpose == "pilot" and observation.outcome != "truncated":
                                    run.error = f"Pilot stopped at sample {order} ({observation.outcome})."
                                    raise ValueError("pilot request failed")
                                continue
                            row.score_error = "pending"
                            commit([row])
                            async with scoring:
                                try:
                                    if (
                                        case.primary_metric is not None
                                        and case.primary_metric not in BINARY_METRICS
                                    ):
                                        row.metric_value = await asyncio.to_thread(
                                            official_value, case, observation.answer
                                        )
                                    else:
                                        row.correct = await asyncio.to_thread(score, case, observation.answer)
                                    row.score_error = (
                                        "unavailable"
                                        if row.correct is None and row.metric_value is None
                                        else None
                                    )
                                except (sqlite3.Error, OSError, MemoryError):
                                    raise
                                except Exception as exc:
                                    # Adapter messages may contain input text or credentials.
                                    row.score_error = type(exc).__name__
                                    log.warning(
                                        "Scoring failed run=%s sequence=%s type=%s",
                                        run.id,
                                        order,
                                        row.score_error,
                                    )
                                if row.score_error:
                                    run.scoring_errors += 1
                                    had_failures = True
                                    if error_types.get(index) != row.score_error:
                                        failures[index] = 0
                                        error_types[index] = row.score_error
                                    failures[index] += 1
                                    if failures[index] >= 3 and index not in disabled:
                                        disabled.add(index)
                                        run.error = (
                                            f"Scoring suspended after 3 consecutive {row.score_error} errors. "
                                            f"Check the adapter for {case.scorer}. Run {run.id}, sample {order}."
                                        )
                                else:
                                    failures[index] = 0
                                if not self.store.save_score(run, row):
                                    raise LeaseLost()
                                if (
                                    row.score_error
                                    and isinstance(settings, QualityTest)
                                    and settings.strict_scoring
                                ):
                                    run.error = f"Scoring failed at sample {order} ({row.score_error})."
                                    raise ValueError("strict scoring")

                    async with asyncio.TaskGroup() as workers:
                        for _ in range(min(width, len(cases))):
                            workers.create_task(evaluate())
                    sequence = len(cases) * len(arms)

                for workload in workloads:
                    for concurrency in workload.concurrency:
                        for side, deployment in arms:
                            await measure_group(workload, concurrency, side, deployment)

            run.status = "partial" if had_failures else "completed"
        except asyncio.CancelledError:
            run.status = "interrupted"
            run.error = run.error or "Execution was interrupted. Recorded results are available."
        except TimeoutError:
            run.status = "partial"
            run.error = "The test reached the overall time budget."
        except LeaseLost:
            return
        except Exception as exc:
            cause = exc
            while isinstance(cause, ExceptionGroup):
                cause = cause.exceptions[0]
            if isinstance(cause, LeaseLost):
                return
            if isinstance(cause, sqlite3.Error):
                run.error = f"Database write failed. Check disk space and permissions. Run {run.id}"
            log.error("Evaluation worker failed run=%s type=%s", run.id, type(cause).__name__)
            run.status = "failed"
            preparation_errors = {
                "loading_dataset": "无法加载 EvalScope 题库。请检查数据源连接、访问权限和缓存目录，随后重新运行。",
                "loading_workload": "无法准备压测输入。请检查所选数据源、Tokenizer 目录和服务日志。",
            }
            run.error = run.error or preparation_errors.get(
                run.phase, "Execution failed. Review recorded results and the server log."
            )
        finally:
            heartbeat_task.cancel()
            with suppress(asyncio.CancelledError):
                await heartbeat_task

        run.phase = "finished"
        run.finished_at = datetime.now(UTC)
        run.in_flight = 0
        try:
            self.store.finish(run)
        except sqlite3.Error:
            self.write_failures.add(run.id)
            log.error("Cannot finalize run %s. Check database disk space and permissions.", run.id)
