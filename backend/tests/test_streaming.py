import asyncio
import json
from unittest import IsolatedAsyncioTestCase, TestCase

import httpx2 as httpx

from model_caliper.models import Deployment
from model_caliper.streaming import StreamState, measure

DEPLOYMENT = Deployment(
    name="Test",
    endpoint="http://fixture.test/v1",
    served_model_id="model",
    model_name="Test",
    model_revision="rev",
    precision="BF16",
    runtime="test",
    device_type="test",
    device_count=1,
)


def frame(**fields):
    return ("data: " + json.dumps(fields, ensure_ascii=False) + "\r\n\r\n").encode("utf-8")


def delta(**fields):
    return frame(choices=[{"index": 0, "delta": fields, "finish_reason": None}])


def finish(reason="stop"):
    return frame(choices=[{"index": 0, "delta": {}, "finish_reason": reason}])


USAGE = frame(
    choices=[],
    usage={
        "prompt_tokens": 14,
        "completion_tokens": 4,
        "total_tokens": 18,
        "completion_tokens_details": {"reasoning_tokens": 1},
    },
)
DONE = b"data: [DONE]\r\n\r\n"


class Bytes(httpx.AsyncByteStream):
    def __init__(self, chunks, delay=0):
        self.chunks = chunks
        self.delay = delay

    async def __aiter__(self):
        for part in self.chunks:
            if self.delay:
                await asyncio.sleep(self.delay)
            if isinstance(part, Exception):
                raise part
            yield part


class ClockTests(TestCase):
    def test_first_reasoning_and_first_visible_text_use_separate_clocks(self):
        state = StreamState(started_ns=1_000_000_000)
        state.ingest({"choices": [{"delta": {"role": "assistant", "content": " "}}]}, 1_004_000_000)
        state.ingest({"choices": [{"delta": {"content": "<th"}}]}, 1_010_000_000)
        state.ingest({"choices": [{"delta": {"content": "ink>reason</thi"}}]}, 1_020_000_000)
        state.ingest({"choices": [{"delta": {"content": "nk>答案"}}]}, 1_050_000_000)
        state.ingest({"choices": [{"delta": {"content": "。"}, "finish_reason": "stop"}]}, 1_060_000_000)
        state.ingest({"usage": {"prompt_tokens": 14, "completion_tokens": 4}}, 1_072_000_000)
        state.done = True
        value = state.result(1_080_000_000, None, 200)
        self.assertEqual(value.outcome, "ok")
        self.assertEqual(value.answer.strip(), "答案。")
        self.assertEqual((value.ttft_ms, value.first_answer_ms, value.e2e_ms), (20, 50, 80))
        self.assertAlmostEqual(value.tpot_ms, 40 / 3)
        self.assertEqual(value.usage.completion_tokens, 4)


class HTTPStreamTests(IsolatedAsyncioTestCase):
    async def test_long_stream_and_idle_protection(self):
        chunks = [delta(content="文") * 32769, finish("length"), DONE]
        result = await self.observe(chunks, timeout=20)
        self.assertEqual((result.outcome, result.answer), ("truncated", "文" * 32769))
        stalled = await self.observe([delta(content="") * 4100], timeout=5)
        self.assertEqual(stalled.outcome, "client_limit")
        self.assertTrue(stalled.limit_detail)
        for chunks in (
            [b": keep-alive\n\n" * 5000],
            [b"data: " + b"x" * 1_100_001 + b"\n\n"],
            [delta(content="x" * 1_000_001)],
        ):
            limited = await self.observe(chunks, timeout=5)
            self.assertEqual(limited.outcome, "client_limit")
            self.assertIn(">", limited.limit_detail)
        raw = delta(content="中文") + finish() + DONE
        result = await self.observe([bytes([c]) for c in raw])
        self.assertEqual((result.answer, result.outcome), ("中文", "ok"))

    async def test_literal_prefix_and_unclosed_thinking(self):
        for value in ("<", "<t", "<thi", "<think", "<2"):
            state = StreamState(started_ns=0)
            state.ingest({"choices": [{"delta": {"content": value}, "finish_reason": "stop"}]}, 1230000)
            state.done = True
            result = state.result(9500000, None, 200)
            self.assertEqual((result.answer, result.ttft_ms, result.first_answer_ms), (value, 1.23, 1.23))
        for reason, expected in [("length", "truncated"), ("stop", "empty_answer")]:
            result = await self.observe(
                [delta(content="<th"), delta(content="ink>private"), finish(reason), DONE]
            )
            self.assertEqual(
                (result.answer, result.outcome, result.unfinished_thinking), ("", expected, True)
            )
            self.assertIsNone(result.first_answer_ms)
            self.assertTrue(result.reasoning_observed)
            nonstream = {"choices": [{"message": {"content": "<think>private"}, "finish_reason": reason}]}

            async def respond(request):
                return httpx.Response(200, json=nonstream)

            async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
                result = await measure(client, DEPLOYMENT, "Question", 64, 2, stream=False)
            self.assertEqual(
                (result.answer, result.outcome, result.ttft_ms, result.first_answer_ms, result.tpot_ms),
                ("", expected, None, None, None),
            )

    async def test_switch_wire_mapping(self):
        for control, mode, expected in [
            ("template", "off", {"chat_template_kwargs": {"enable_thinking": False}}),
            ("top_level", "on", {"enable_thinking": True}),
            ("unknown", "default", {}),
            ("always_on", "on", {}),
        ]:

            async def respond(request):
                payload = json.loads(request.content)
                self.assertEqual(
                    {
                        k: v
                        for k, v in payload.items()
                        if k in ("enable_thinking", "chat_template_kwargs", "extra_body")
                    },
                    expected,
                )
                return httpx.Response(
                    200,
                    headers={"Content-Type": "text/event-stream"},
                    stream=Bytes([delta(content="ok"), finish(), DONE]),
                )

            async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
                dep = DEPLOYMENT.model_copy(update={"thinking_control": control})
                self.assertEqual(
                    (await measure(client, dep, "test", 32, 2, thinking_mode=mode)).outcome, "ok"
                )

    async def test_optional_generation_parameters_are_forwarded_including_zero(self):
        async def handler(request):
            body = json.loads(request.content)
            self.assertEqual(
                {key: body[key] for key in ("temperature", "top_p", "seed", "frequency_penalty")},
                {"temperature": 0, "top_p": 0.9, "seed": 0, "frequency_penalty": -0.25},
            )
            self.assertNotIn("presence_penalty", body)
            self.assertEqual(body["messages"][0], {"role": "system", "content": "Be concise"})
            return httpx.Response(
                200,
                headers={"Content-Type": "text/event-stream"},
                stream=Bytes([delta(content="yes"), finish(), DONE]),
            )

        async with httpx.AsyncClient(transport=httpx.MockTransport(handler), trust_env=False) as client:
            observation = await measure(
                client,
                DEPLOYMENT,
                "Question",
                64,
                1,
                system_prompt="Be concise",
                temperature=0,
                top_p=0.9,
                seed=0,
                frequency_penalty=-0.25,
            )
        self.assertEqual(observation.outcome, "ok")

    async def observe(self, chunks, status=200, content_type="text/event-stream", delay=0, timeout=1):
        async def handler(request):
            self.assertEqual(str(request.url), "http://fixture.test/v1/chat/completions")
            request_body = json.loads(request.content)
            self.assertEqual(request_body["stream_options"], {"include_usage": True})
            self.assertEqual(request_body["messages"], [{"role": "user", "content": "Question"}])
            return httpx.Response(status, headers={"Content-Type": content_type}, stream=Bytes(chunks, delay))

        async with httpx.AsyncClient(transport=httpx.MockTransport(handler), trust_env=False) as client:
            return await measure(client, DEPLOYMENT, "Question", 64, timeout)

    async def test_role_and_usage_only_frames_do_not_trigger_ttft(self):
        content = delta(content="四")
        value = await self.observe(
            [
                b": ping\r\n\r\n",
                delta(role="assistant", content=""),
                delta(reasoning_content="1+3"),
                content[: len(content) // 2],
                content[len(content) // 2 :],
                delta(content="。"),
                finish(),
                USAGE,
                DONE,
            ],
            delay=0.003,
        )
        self.assertEqual(value.outcome, "ok")
        self.assertTrue(value.terminal_marker)
        self.assertEqual(value.answer, "四。")
        self.assertLess(value.ttft_ms, value.first_answer_ms)
        self.assertLess(value.first_answer_ms, value.e2e_ms)
        self.assertEqual(
            (value.usage.prompt_tokens, value.usage.completion_tokens, value.usage.reasoning_tokens),
            (14, 4, 1),
        )

    async def test_missing_and_conflicting_usage_are_unknown(self):
        missing = await self.observe([delta(content="yes"), finish(), DONE])
        self.assertIsNone(missing.usage)
        self.assertEqual((missing.outcome, missing.usage_status), ("ok", "missing"))
        invalid = await self.observe(
            [
                delta(content="yes"),
                finish(),
                USAGE,
                frame(choices=[], usage={"prompt_tokens": 14, "completion_tokens": 5}),
                DONE,
            ]
        )
        self.assertIsNone(invalid.usage)
        self.assertEqual((invalid.outcome, invalid.usage_status), ("ok", "invalid"))
        wrong_total = await self.observe(
            [
                delta(content="yes"),
                finish(),
                frame(choices=[], usage={"prompt_tokens": 14, "completion_tokens": 4, "total_tokens": 90}),
                DONE,
            ]
        )
        self.assertEqual(wrong_total.usage_status, "invalid")

    async def test_failures_preserve_status_and_partial_evidence(self):
        scenarios = [
            ("incomplete", [delta(content="partial"), finish()], 200, "text/event-stream"),
            (
                "stream_error",
                [delta(content="partial"), frame(error={"message": "fixture"})],
                200,
                "text/event-stream",
            ),
            (
                "transport_error",
                [delta(content="partial"), httpx.ReadError("fixture")],
                200,
                "text/event-stream",
            ),
            ("truncated", [delta(content="partial"), finish("length"), DONE], 200, "text/event-stream"),
            (
                "empty_answer",
                [delta(reasoning_content="thinking"), finish(), USAGE, DONE],
                200,
                "text/event-stream",
            ),
            ("protocol_error", [b"data: {bad}\n\n"], 200, "text/event-stream"),
            ("protocol_error", [b"{}"], 200, "application/json"),
            ("http_error", [], 429, "application/json"),
            ("unsupported_finish", [finish("tool_calls"), DONE], 200, "text/event-stream"),
        ]
        for expected, chunks, status, content_type in scenarios:
            with self.subTest(outcome=expected):
                value = await self.observe(chunks, status=status, content_type=content_type)
                self.assertEqual((value.outcome, value.http_status), (expected, status))
                if expected in {"incomplete", "stream_error", "transport_error", "truncated"}:
                    self.assertEqual(value.answer, "partial")
                if expected == "empty_answer":
                    self.assertIsNone(value.first_answer_ms)
        timeout = await self.observe([delta(content="late")], delay=0.1, timeout=0.01)
        self.assertEqual(timeout.outcome, "timeout")
        self.assertIsNone(timeout.ttft_ms)
