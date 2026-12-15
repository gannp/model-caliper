"""Local SSE fixture for integration checks and demo reports."""

import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from time import sleep, time

ANSWERS = [
    ("17 乘以 6", "102"),
    ("24 件物品", "15"),
    ("北门代号", "J2"),
    ("送货很快", "正面"),
    ("一小时", "60"),
    ("颜色蓝色", '{"count":3,"color":"蓝色"}'),
]


class FixtureHandler(BaseHTTPRequestHandler):
    def do_POST(self):
        if self.path.rstrip("/") != "/v1/chat/completions":
            self.send_error(404)
            return
        payload = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        model = payload.get("model")
        if model not in {"fixture-bf16", "fixture-int4"}:
            self.send_error(400)
            return
        self.chunk_metadata = {
            "id": "chatcmpl-fixture",
            "created": int(time()),
            "model": model,
            "object": "chat.completion.chunk",
        }
        prompt = payload["messages"][0]["content"]
        answer = next((answer for marker, answer in ANSWERS if marker in prompt), "unknown")
        if model == "fixture-int4" and "北门代号" in prompt:
            answer = "R7"

        self.send_response(200)
        if not payload.get("stream"):
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(
                json.dumps(
                    {
                        "choices": [
                            {
                                "index": 0,
                                "message": {"role": "assistant", "content": answer},
                                "finish_reason": "stop",
                            }
                        ],
                        "usage": {"prompt_tokens": 12, "completion_tokens": 2, "total_tokens": 14},
                    }
                ).encode()
            )
            return
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.end_headers()
        try:
            self.event(choices=[{"index": 0, "delta": {"role": "assistant"}}])
            sleep(0.012 if model == "fixture-bf16" else 0.006)
            self.event(choices=[{"index": 0, "delta": {"reasoning_content": "fixture"}}])
            sleep(0.012 if model == "fixture-bf16" else 0.006)
            self.event(choices=[{"index": 0, "delta": {"content": answer}}])
            self.event(choices=[{"index": 0, "delta": {}, "finish_reason": "stop"}])
            if payload.get("stream_options", {}).get("include_usage"):
                simulated_input = max(1, len(prompt) // 4)
                simulated_output = max(2, len(answer) // 4 + 1)
                self.event(
                    choices=[],
                    usage={
                        "prompt_tokens": simulated_input,
                        "completion_tokens": simulated_output,
                        "total_tokens": simulated_input + simulated_output,
                        "completion_tokens_details": {"reasoning_tokens": 1},
                    },
                )
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()
        except (ConnectionError, BrokenPipeError):
            pass

    def event(self, **payload):
        self.wfile.write(
            ("data: " + json.dumps(self.chunk_metadata | payload, ensure_ascii=False) + "\n\n").encode(
                "utf-8"
            )
        )
        self.wfile.flush()

    def log_message(self, *_args):
        pass


if __name__ == "__main__":
    from argparse import ArgumentParser

    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=18008)
    arguments = parser.parse_args()
    with ThreadingHTTPServer(("127.0.0.1", arguments.port), FixtureHandler) as fixture:
        print(f"Fixture at http://127.0.0.1:{fixture.server_port}/v1", flush=True)
        fixture.serve_forever()
