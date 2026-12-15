"""Offline comparisons with the actual pinned upstream library, without a model or hub."""

import json
from unittest import IsolatedAsyncioTestCase, skipUnless
from unittest.mock import call, patch

import httpx2 as httpx
from test_streaming import DEPLOYMENT, DONE, USAGE, Bytes, delta, finish

from model_caliper.datasets import Case, Dataset, DatasetInput
from model_caliper.evalscope_bridge import evalscope_installed
from model_caliper.results import Evidence, performance
from model_caliper.runner import Runner, dispatch_offsets, wait_until
from model_caliper.streaming import measure
from model_caliper.test_config import DatasetSelection, QualityTest


class AlignmentTests(IsolatedAsyncioTestCase):
    async def test_rate_limit_waits_again_after_early_timer_wakeup(self):
        with (
            patch("model_caliper.runner.perf_counter", side_effect=[1.0, 1.75, 2.0, 2.25]),
            patch("model_caliper.runner.asyncio.sleep") as delay,
        ):
            await wait_until(2.0)
            await wait_until(2.0)  # An overdue dispatch should not wait again.
            self.assertEqual(delay.await_args_list, [call(1.0), call(0.25)])

    @skipUnless(evalscope_installed(), "requires upstream dataset classes")
    async def test_subset_limits_and_repeats_match_dataset_dict(self):
        from evalscope.api.dataset.dataset import DatasetDict, MemoryDataset, Sample

        cases = [
            Case(id=f"{group}-{i}", prompt=f"{group} Q{i}", expected="A", scorer="evalscope-mmlu_pro")
            for group in ("math", "history")
            for i in range(4)
        ]
        samples = [Sample(input=c.prompt, target=c.expected, subset_key=c.subset_name) for c in cases]
        upstream = DatasetDict.from_dataset(MemoryDataset(samples), ["math", "history"], limit=2, repeats=3)
        expected = [s.input for subset in upstream.values() for s in subset]
        datasets = tuple(
            Dataset.freeze(DatasetInput(id=name, revision="v1", cases=cases)) for name in ("one", "two")
        )
        test = QualityTest(
            name="Trial",
            deployment_id=DEPLOYMENT.id,
            datasets=tuple(DatasetSelection(dataset_id=d.id, dataset_revision=d.revision) for d in datasets),
            sample_limit=2,
            limit_scope="subset",
            repeats=3,
        )
        runner = Runner(None)
        refs, selected = await runner.prepare_quality(test, datasets)
        self.assertEqual([r.sample_count for r in refs], [12, 12])
        self.assertEqual([c.prompt for c in selected], expected * 2)
        fractional = test.model_copy(update={"sample_limit": 0.5})
        self.assertEqual((await runner.prepare_quality(fractional, datasets))[1], selected)
        legacy = test.model_copy(update={"limit_scope": "total", "repeats": 1})
        refs, _ = await runner.prepare_quality(legacy, datasets)
        self.assertEqual([r.sample_count for r in refs], [2, 0])

    @skipUnless(evalscope_installed(), "requires upstream OpenAI serializer")
    async def test_json_request_matches_upstream_openai_params(self):
        from evalscope.api.model.generate_config import GenerateConfig
        from evalscope.models.utils.openai import openai_completion_params

        params = dict(stream=False, top_k=10, seed=0, temperature=0, top_p=0.92, reasoning_effort="low")
        expected = openai_completion_params("model", GenerateConfig(**params), False)

        async def handler(request):
            body = json.loads(request.content)
            self.assertEqual(body.pop("messages"), [{"role": "user", "content": "Question"}])
            self.assertEqual(body, expected)
            return httpx.Response(
                200, json={"choices": [{"message": {"content": "yes"}, "finish_reason": "stop"}]}
            )

        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            result = await measure(client, DEPLOYMENT, "Question", None, 5, **params)
        self.assertEqual(
            (result.outcome, result.answer, result.ttft_ms, result.tpot_ms), ("ok", "yes", None, None)
        )

    @skipUnless(evalscope_installed(), "requires upstream performance metrics")
    async def test_identical_events_match_perf_metrics(self):
        from evalscope.perf.utils.benchmark_util import BenchmarkData, MetricsAccumulator
        from evalscope.perf.utils.db_util import calculate_percentiles

        accumulator = MetricsAccumulator()
        rows = []
        for i, reason in enumerate(("length", "stop")):

            async def handler(request):
                return httpx.Response(
                    200,
                    headers={"Content-Type": "text/event-stream"},
                    stream=Bytes([delta(content="text"), finish(reason), USAGE, DONE]),
                )

            ms = 100 + i * 100
            with patch(
                "model_caliper.streaming.perf_counter_ns",
                side_effect=[
                    0,
                    10_000_000,
                    20_000_000,
                    ms * 1_000_000,
                    (ms + 8) * 1_000_000,
                ],
            ):
                async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
                    result = await measure(client, DEPLOYMENT, "Question", 4, 5, performance_mode=True)
            rows.append(
                Evidence(
                    sequence=i + 1, side="single", phase="performance", case_id=str(i), observation=result
                )
            )
            datum = BenchmarkData(
                start_time=1.0,
                completed_time=1.0 + ms / 1000,
                is_stream=True,
                success=True,
                query_latency=ms / 1000,
                first_chunk_latency=0.01,
                prompt_tokens=14,
                completion_tokens=4,
            )
            accumulator.update(datum, None)
            self.assertAlmostEqual(result.tpot_ms, datum.time_per_output_token * 1000)
        ref = accumulator.to_result()
        group = performance("single", "fixed", 0, 4, 2, 2, 0.2, rows, standard=True)
        self.assertEqual(group.successful, ref.succeed_requests)
        self.assertEqual(group.outcomes, {"truncated": 1, "ok": 1})
        self.assertEqual(group.p95_e2e_ms, calculate_percentiles([100, 200], [95])[95])
        self.assertAlmostEqual(group.mean_tpot_ms, ref.avg_time_per_output_token * 1000)
        self.assertAlmostEqual(group.mean_ttft_ms, ref.avg_first_chunk_latency * 1000)
        self.assertAlmostEqual(group.mean_e2e_ms, ref.avg_latency * 1000)
        self.assertAlmostEqual(group.requests_per_s, ref.qps)
        self.assertAlmostEqual(group.output_tokens_per_s, ref.avg_output_token_throughput)
        self.assertAlmostEqual(group.total_tokens_per_s, ref.avg_total_token_throughput)

    def test_rate_pacing_is_reproducible_and_normalized(self):
        offsets = dispatch_offsets(12, 3, 42)
        self.assertEqual(offsets, dispatch_offsets(12, 3, 42))
        self.assertEqual(offsets, sorted(offsets))
        self.assertAlmostEqual(offsets[-1], 4)
        self.assertNotAlmostEqual(offsets[1] - offsets[0], offsets[2] - offsets[1])
