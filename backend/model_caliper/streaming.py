"""OpenAI-compatible Chat Completions over SSE or JSON."""

import asyncio
import json
from dataclasses import dataclass, field
from time import perf_counter_ns
from typing import Literal

import httpx2 as httpx

from .models import Contract, Deployment

Outcome = Literal[
    "ok",
    "truncated",
    "http_error",
    "timeout",
    "transport_error",
    "stream_error",
    "client_limit",
    "protocol_error",
    "incomplete",
    "empty_answer",
    "unsupported_finish",
]
UsageStatus = Literal["valid", "missing", "invalid"]


class Usage(Contract):
    prompt_tokens: int
    completion_tokens: int
    reasoning_tokens: int | None = None


class Observation(Contract):
    outcome: Outcome
    http_status: int | None
    answer: str
    reasoning_observed: bool = False
    unfinished_thinking: bool = False
    limit_detail: str | None = None
    finish_reason: str | None
    terminal_marker: bool
    ttft_ms: float | None
    first_answer_ms: float | None
    e2e_ms: float
    tpot_ms: float | None
    usage_status: UsageStatus
    usage: Usage | None


class ClientLimit(ValueError):
    pass


class InvalidStream(ValueError):
    pass


def parse_usage(raw: object) -> Usage:
    if not isinstance(raw, dict):
        raise InvalidStream()
    prompt = raw.get("prompt_tokens")
    completion = raw.get("completion_tokens")
    total = raw.get("total_tokens")
    details = raw.get("completion_tokens_details")
    if details is not None and not isinstance(details, dict):
        raise InvalidStream()
    reasoning = details.get("reasoning_tokens") if details else None
    required = (prompt, completion)
    optional = (total, reasoning)
    if any(type(count) is not int or count < 0 for count in required):
        raise InvalidStream()
    if any(count is not None and (type(count) is not int or count < 0) for count in optional):
        raise InvalidStream()
    if total is not None and total != prompt + completion:
        raise InvalidStream()
    if reasoning is not None and reasoning > completion:
        raise InvalidStream()
    return Usage(prompt_tokens=prompt, completion_tokens=completion, reasoning_tokens=reasoning)


@dataclass
class StreamState:
    started_ns: int
    first_ns: int | None = None
    answer_ns: int | None = None
    last_output_ns: int | None = None
    visible: list[str] = field(default_factory=list)
    finish: str | None = None
    done: bool = False
    streamed_reasoning: bool = False
    usage: Usage | None = None
    invalid_usage: bool = False
    pending: str = ""
    pending_ns: int | None = None
    inside_think: bool = False
    text_size: int = 0

    def record(self, text: str, now: int, *, reasoning: bool) -> None:
        if text and not reasoning:
            self.visible.append(text)
        if text.strip():
            self.first_ns = self.first_ns if self.first_ns is not None else now
            self.last_output_ns = now
            if reasoning:
                self.streamed_reasoning = True
            elif self.answer_ns is None:
                self.answer_ns = now

    def content(self, chunk: str, now: int) -> None:
        # Hold only a suffix that may be part of a split thinking tag.
        self.pending += chunk
        while self.pending:
            tag = "</think>" if self.inside_think else "<think>"
            index = self.pending.find(tag)
            timestamp = self.pending_ns if self.pending_ns is not None else now
            if index >= 0:
                self.record(self.pending[:index], timestamp, reasoning=self.inside_think)
                self.pending_ns = None
                self.pending = self.pending[index + len(tag) :]
                self.inside_think = not self.inside_think
                continue
            keep = next((size for size in range(len(tag) - 1, 0, -1) if self.pending.endswith(tag[:size])), 0)
            split = len(self.pending) - keep
            self.record(self.pending[:split], timestamp, reasoning=self.inside_think)
            self.pending_ns = (now if split else timestamp) if keep else None
            self.pending = self.pending[split:]
            break

    def ingest(self, raw: dict, now: int) -> None:
        if raw.get("usage") is not None:
            try:
                usage = parse_usage(raw["usage"])
                if self.usage is not None and usage != self.usage:
                    raise InvalidStream()
                self.usage = usage
            except InvalidStream:
                self.invalid_usage = True

        choices = raw.get("choices", [])
        if not isinstance(choices, list) or len(choices) > 1:
            raise InvalidStream()
        if not choices:
            return
        choice = choices[0]
        if not isinstance(choice, dict) or choice.get("index", 0) != 0:
            raise InvalidStream()
        delta = choice.get("delta")
        if delta is None:
            delta = {}
        if not isinstance(delta, dict):
            raise InvalidStream()
        reasoning = delta.get("reasoning_content") or delta.get("reasoning") or ""
        content = delta.get("content") or ""
        if not isinstance(reasoning, str) or not isinstance(content, str):
            raise InvalidStream()
        if self.finish is not None and (content or reasoning):
            raise InvalidStream()
        self.text_size += len(reasoning) + len(content)
        if self.text_size > 1_000_000:
            raise ClientLimit(f"text {self.text_size} > 1000000 characters")
        if reasoning:
            self.record(reasoning, now, reasoning=True)
        if content:
            self.content(content, now)
        finish = choice.get("finish_reason")
        if finish is not None:
            if not isinstance(finish, str) or (self.finish is not None and finish != self.finish):
                raise InvalidStream()
            self.finish = finish

    def result(
        self,
        stopped_ns: int,
        outcome: Outcome | None,
        http_status: int | None,
    ) -> Observation:
        if self.pending:
            self.record(
                self.pending,
                self.pending_ns if self.pending_ns is not None else stopped_ns,
                reasoning=self.inside_think,
            )
            self.pending = ""
        answer = "".join(self.visible)
        if outcome is None:
            if not self.done or self.finish is None:
                outcome = "incomplete"
            elif self.finish == "length":
                outcome = "truncated"
            elif self.finish != "stop":
                outcome = "unsupported_finish"
            elif self.inside_think or not answer.strip():
                outcome = "empty_answer"
            else:
                outcome = "ok"

        usage = None if self.invalid_usage else self.usage
        usage_status = "invalid" if self.invalid_usage else "valid" if usage else "missing"
        tpot = None
        if (
            outcome in ("ok", "truncated")
            and usage
            and usage.completion_tokens > 1
            and self.first_ns is not None
            and self.last_output_ns is not None
            and self.last_output_ns > self.first_ns
            and (usage.reasoning_tokens == 0 or self.streamed_reasoning)
        ):
            tpot = (self.last_output_ns - self.first_ns) / 1e6 / (usage.completion_tokens - 1)
        return Observation(
            outcome=outcome,
            http_status=http_status,
            answer=answer,
            reasoning_observed=self.streamed_reasoning or bool(usage and usage.reasoning_tokens),
            unfinished_thinking=self.inside_think,
            finish_reason=self.finish,
            terminal_marker=self.done,
            ttft_ms=self.elapsed(self.first_ns),
            first_answer_ms=self.elapsed(self.answer_ns),
            e2e_ms=(stopped_ns - self.started_ns) / 1e6,
            tpot_ms=tpot,
            usage_status=usage_status,
            usage=usage,
        )

    def elapsed(self, timestamp: int | None) -> float | None:
        return (timestamp - self.started_ns) / 1e6 if timestamp is not None else None


async def bounded_chunks(response: httpx.Response):
    # Bound decoded bytes, not the number of events a provider splits them into.
    received = 0
    async for part in response.aiter_bytes():
        received += len(part)
        if received > 128 * 1024 * 1024:
            raise ClientLimit(f"response {received} > 134217728 bytes")
        yield part


async def stream_lines(response: httpx.Response):
    buf = bytearray()
    trailing_cr = False
    async for part in bounded_chunks(response):
        if not part:
            continue
        if trailing_cr and part.startswith(b"\n"):
            part = part[1:]
        trailing_cr = part.endswith(b"\r")
        pieces = part.replace(b"\r\n", b"\n").replace(b"\r", b"\n").split(b"\n")
        for i, piece in enumerate(pieces):
            buf.extend(piece)
            if len(buf) > 4_400_000:
                raise ClientLimit(f"SSE line {len(buf)} > 4400000 bytes")
            if i < len(pieces) - 1:
                yield buf.decode("utf-8")
                buf.clear()


async def sse_payloads(response: httpx.Response):
    lines = []
    length = 0
    idle_lines = 0
    async for line in stream_lines(response):
        if line.startswith("data:"):
            idle_lines = 0
        else:
            idle_lines += 1
            if idle_lines > 8192:
                raise ClientLimit(f"{idle_lines} > 8192 consecutive SSE lines without data")
        if not line:
            if lines:
                yield "\n".join(lines)
                lines.clear()
                length = 0
        elif line.startswith("data:"):
            value = line[5:].removeprefix(" ")
            length += len(value) + 1
            if length > 1_100_000:
                raise ClientLimit(f"SSE event {length} > 1100000 characters")
            lines.append(value)
    # An event without its terminating blank line is incomplete by SSE rules.


def chat_url(deployment: Deployment) -> str:
    endpoint = str(deployment.endpoint).rstrip("/")
    return endpoint if endpoint.endswith("/chat/completions") else endpoint + "/chat/completions"


def thinking_fields(deployment: Deployment, mode: str) -> dict:
    if mode not in ("default", "on", "off", "legacy_on"):
        raise ValueError("Unknown thinking mode.")
    control = deployment.thinking_control
    if mode == "default":
        return {}
    if mode == "legacy_on":
        return {"enable_thinking": True}
    if control == "always_" + mode:
        return {}
    if control not in ("template", "top_level"):
        raise ValueError("Configure the model's thinking control before selecting this mode.")
    field = {"enable_thinking": mode == "on"}
    return {"chat_template_kwargs": field} if control == "template" else field


def reasoning_fields(deployment: Deployment, mode: str, budget: int | None, effort: str | None) -> dict:
    fields = thinking_fields(deployment, mode)
    if (budget is not None or effort) and (mode == "off" or deployment.thinking_control == "always_off"):
        raise ValueError("Reasoning parameters conflict with disabled thinking.")
    if budget is not None:
        if deployment.thinking_budget_parameter == "chat_template_kwargs.thinking_budget":
            fields.setdefault("chat_template_kwargs", {})["thinking_budget"] = budget
        elif deployment.thinking_budget_parameter == "thinking_budget":
            fields["thinking_budget"] = budget
        else:
            raise ValueError("The endpoint has no configured thinking budget field.")
    if effort:
        fields["reasoning_effort"] = effort
    return fields


async def measure(
    client: httpx.AsyncClient,
    deployment: Deployment,
    prompt: str | list[dict[str, str]],
    max_tokens: int | None,
    deadline_s: float,
    api_key: str | None = None,
    *,
    system_prompt: str | None = None,
    temperature: float | None = None,
    top_p: float | None = None,
    seed: int | None = None,
    frequency_penalty: float | None = None,
    presence_penalty: float | None = None,
    min_tokens: int | None = None,
    stream: bool = True,
    performance_mode: bool = False,
    thinking_budget: int | None = None,
    top_k: int | None = None,
    reasoning_effort: str | None = None,
    thinking_mode: str = "default",
) -> Observation:
    messages = [{"role": "user", "content": prompt}] if isinstance(prompt, str) else list(prompt)
    if system_prompt is not None:
        messages.insert(0, {"role": "system", "content": system_prompt})
    payload = {
        "model": deployment.served_model_id,
        "messages": messages,
        "stream": stream,
    }
    if max_tokens is not None:
        payload[deployment.max_tokens_parameter] = max_tokens
    if min_tokens is not None:
        payload["min_tokens"] = min_tokens
    payload.update(reasoning_fields(deployment, thinking_mode, thinking_budget, reasoning_effort))
    generation = {
        "temperature": temperature,
        "top_p": top_p,
        "seed": seed,
        "top_k": top_k,
        "frequency_penalty": frequency_penalty,
        "presence_penalty": presence_penalty,
    }
    payload.update({name: value for name, value in generation.items() if value is not None})
    if stream and deployment.request_usage:
        payload["stream_options"] = {"include_usage": True}
    headers = {"Accept": "text/event-stream" if stream else "application/json"}
    if api_key:
        headers["Authorization"] = "Bearer " + api_key
    state = StreamState(perf_counter_ns())
    http_status = None
    outcome = None
    limit_detail = None
    terminal_ns = None
    last_event_ns = None
    try:
        async with asyncio.timeout(deadline_s):
            async with client.stream("POST", chat_url(deployment), json=payload, headers=headers) as response:
                http_status = response.status_code
                if not response.is_success:
                    outcome = "http_error"
                elif not stream:
                    body = bytearray()
                    async for part in bounded_chunks(response):
                        body.extend(part)
                    value = json.loads(body)
                    if not isinstance(value, dict):
                        raise InvalidStream()
                    if value.get("error") is not None or value.get("object") == "error":
                        outcome = "stream_error"
                    else:
                        choices = value.get("choices")
                        if (
                            not isinstance(choices, list)
                            or len(choices) != 1
                            or not isinstance(choices[0], dict)
                        ):
                            raise InvalidStream()
                        choice = choices[0]
                        if not isinstance(choice.get("message"), dict):
                            raise InvalidStream()
                        terminal_ns = perf_counter_ns()
                        state.ingest(
                            {
                                "choices": [{**choice, "delta": choice["message"]}],
                                "usage": value.get("usage"),
                            },
                            terminal_ns,
                        )
                        state.done = True
                        # A JSON completion exposes only end-to-end timing.
                        state.first_ns = state.answer_ns = state.last_output_ns = None
                elif (
                    response.headers.get("content-type", "").partition(";")[0].strip() != "text/event-stream"
                ):
                    outcome = "protocol_error"
                else:
                    idle = 0
                    async for event in sse_payloads(response):
                        now = perf_counter_ns()
                        if event.strip() == "[DONE]":
                            state.done = True
                            terminal_ns = last_event_ns if performance_mode and last_event_ns else now
                            break
                        value = json.loads(event)
                        if not isinstance(value, dict):
                            raise InvalidStream()
                        if value.get("error") is not None or value.get("object") == "error":
                            outcome = "stream_error"
                            terminal_ns = now
                            break
                        previous_size = state.text_size
                        state.ingest(value, now)
                        idle = idle + 1 if state.text_size == previous_size else 0
                        if idle > 4096:
                            raise ClientLimit(f"{idle} > 4096 consecutive events without output")
                        if performance_mode and state.first_ns is None and value.get("choices"):
                            delta = value["choices"][0].get("delta") or {}
                            if (
                                delta.get("content")
                                or delta.get("reasoning_content")
                                or delta.get("reasoning")
                            ):
                                state.first_ns = now
                        last_event_ns = now
    except ClientLimit as exc:
        outcome, limit_detail = "client_limit", str(exc)
    except (TimeoutError, httpx.TimeoutException):
        outcome = "timeout"
    except httpx.HTTPError:
        outcome = "transport_error"
    except (json.JSONDecodeError, InvalidStream, UnicodeError):
        outcome = "protocol_error"

    result = state.result(terminal_ns if terminal_ns is not None else perf_counter_ns(), outcome, http_status)
    result.limit_detail = limit_detail
    if not stream:
        result.ttft_ms = result.first_answer_ms = result.tpot_ms = None
    if performance_mode and result.outcome in ("ok", "truncated") and result.ttft_ms is not None:
        if result.usage and result.usage.completion_tokens > 1:
            result.tpot_ms = (result.e2e_ms - result.ttft_ms) / (result.usage.completion_tokens - 1)
    return result
