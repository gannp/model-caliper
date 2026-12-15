import json
import sqlite3
from contextlib import closing
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event, Thread
from time import monotonic, perf_counter, sleep
from unittest import TestCase, skipUnless
from unittest.mock import patch

from fastapi.testclient import TestClient
from fixture_server import FixtureHandler, ThreadingHTTPServer

from model_caliper.api import create_app
from model_caliper.datasets import Case, Dataset, DatasetInput
from model_caliper.evalscope_bridge import evalscope_installed
from model_caliper.performance_workload import MATERIALS, prompt_digest
from model_caliper.streaming import measure


class ExecutionTests(TestCase):
    def setUp(self):
        db = self.enterContext(TemporaryDirectory())
        self.enterContext(
            patch.dict("os.environ", {"MODELCALIPER_DATASET_CACHE_DIR": str(Path(db) / "cache")})
        )
        self.database = Path(db) / "run.sqlite3"
        server = self.enterContext(ThreadingHTTPServer(("127.0.0.1", 0), FixtureHandler))
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        self.addCleanup(thread.join)
        self.addCleanup(server.shutdown)
        self.url = f"http://127.0.0.1:{server.server_port}/v1"
        self.client = self.enterContext(TestClient(create_app(self.database)))

    def deploy(self, precision, **options):
        response = self.client.post(
            "/api/v1/deployments",
            json={
                "name": precision,
                "endpoint": self.url,
                "served_model_id": "fixture-" + precision.lower(),
                "model_name": "Fixture",
                "model_revision": "1",
                "precision": precision,
                "runtime": "Fixture 1",
                "device_type": "Simulator",
                "device_count": 1,
                "simulated": True,
                "tokenizer_revision": "fixture",
                "chat_template_sha256": "b" * 64,
                **options,
            },
        )
        self.assertEqual(response.status_code, 201, response.text)
        return response.json()["id"]

    def plan(self, candidate=None, **changes):
        response = self.client.post(
            "/api/v1/experiments",
            json={
                "name": "Fixture comparison",
                "purpose": "quantization",
                "dataset_id": "starter-qa",
                "dataset_revision": "v1",
                "baseline_id": self.deploy("BF16"),
                "candidate_id": candidate or self.deploy("INT4"),
                "limits": {"max_quality_drop_pp": 10, "min_request_success_rate": 1},
                **changes,
            },
        )
        self.assertEqual(response.status_code, 201, response.text)
        return response.json()["id"]

    def finish(self, run_id):
        deadline = monotonic() + 10
        while monotonic() < deadline:
            response = self.client.get(f"/api/v1/runs/{run_id}")
            state = response.json()
            if state["status"] != "running":
                return state
            sleep(0.03)
        self.fail("Run did not finish")

    def test_score_failure_revision_and_budget_pilot(self):
        tid = self.deploy("BF16", thinking_control="template")
        settings = dict(
            name="smoke",
            deployment_id=tid,
            dataset_id="starter-qa",
            dataset_revision="v1",
            kind="quality",
            sample_limit=4,
        )
        with patch(
            "model_caliper.runner.score", side_effect=[True, RuntimeError("not for export"), False, True]
        ):
            rid = self.client.post("/api/v1/tests", json=settings).json()["id"]
            self.assertEqual(self.finish(rid)["status"], "partial")
        path = f"/api/v1/tests/{rid}"
        original = self.client.get(path + "/report").json()
        self.assertEqual(original["scored_cases"], 3)
        self.assertEqual(original["cases"][1]["result"]["score_error"], "RuntimeError")
        self.assertNotIn("not for export", str(original))
        with (
            patch("model_caliper.runner.measure") as request,
            patch("model_caliper.runner.score", return_value=True) as grade,
        ):
            new = self.client.post(path + "/rescore").json()["id"]
            self.assertEqual(self.finish(new)["status"], "completed")
            request.assert_not_called()
            grade.assert_called_once()
        self.assertEqual(self.client.get(path + "/report").json(), original)
        self.assertEqual(self.client.get(f"/api/v1/tests/{new}/report").json()["scored_cases"], 4)
        pilot = dict(deployment_id=tid, max_output_tokens=8192, thinking_mode="on")
        pid = self.client.post(path + "/pilot", json=pilot).json()["id"]
        state = self.finish(pid)
        self.assertEqual((state["purpose"], state["finished_requests"]), ("pilot", 3))
        self.assertEqual(
            self.client.post(path + "/pilot", json={**pilot, "selection": "capped"}).status_code, 422
        )
        self.assertEqual(self.client.get(f"/api/v1/tests/compare?left={rid}&right={pid}").status_code, 422)
        self.assertEqual(
            self.client.post(
                path + "/pilot", json={**pilot, "deployment_id": self.deploy("FP8")}
            ).status_code,
            422,
        )

    def test_switch_diagnostic_and_frozen_limits(self):
        tid = self.deploy(
            "BF16",
            thinking_control="template",
            thinking_budget_parameter="chat_template_kwargs.thinking_budget",
        )
        path = "/api/v1/deployments/" + str(tid) + "/thinking-check"
        rid = self.client.post(path).json()["id"]
        run = self.finish(rid)
        self.assertEqual(run["purpose"], "control")
        self.assertTrue(run["diagnostic"])
        self.assertEqual(run["finished_requests"], 6)
        report = self.client.get(f"/api/v1/tests/{rid}/report").json()
        self.assertFalse(report["performance"])
        self.assertEqual(
            [x["requested_mode"] for x in report["evidence"]], ["default"] * 2 + ["on"] * 2 + ["off"] * 2
        )
        plan = dict(
            name="mode",
            kind="performance",
            deployment_id=tid,
            prompt="hello",
            requests_per_level=1,
            concurrency=[1],
            warmup_requests=0,
            thinking_mode="on",
            thinking_budget=32,
            max_output_tokens=256,
        )
        rid = self.client.post("/api/v1/tests", json=plan).json()["id"]
        self.assertEqual(
            self.finish(rid)["reasoning_parameters"],
            {"chat_template_kwargs": {"enable_thinking": True, "thinking_budget": 32}},
        )
        for override in [
            dict(thinking_mode="off"),
            dict(max_output_tokens=31),
            dict(deployment_id=self.deploy("FP8")),
        ]:
            self.assertEqual(self.client.post("/api/v1/tests", json={**plan, **override}).status_code, 422)

    def test_finalize_failure_and_auth_abort(self):
        from model_caliper.streaming import measure

        async def rejected(*args, **kwargs):
            response = await measure(*args, **kwargs)
            return response.model_copy(update={"http_status": 401, "outcome": "http_error"})

        tid = self.deploy("BF16")
        plan = dict(
            name="abort",
            kind="performance",
            deployment_id=tid,
            prompt="hello",
            requests_per_level=8,
            concurrency=[1],
            warmup_requests=0,
        )
        with patch("model_caliper.runner.measure", side_effect=rejected) as mock:
            rid = self.client.post("/api/v1/tests", json=plan).json()["id"]
            state = self.finish(rid)
            self.assertEqual((state["status"], state["finished_requests"], mock.call_count), ("failed", 1, 1))
            report = self.client.get(f"/api/v1/tests/{rid}/report").json()
            self.assertFalse(report["performance"])
            self.assertEqual(len(report["evidence"]), 1)
        with patch("model_caliper.store.Store.finish", side_effect=sqlite3.OperationalError("disk full")):
            rid = self.client.post("/api/v1/tests", json={**plan, "requests_per_level": 1}).json()["id"]
            state = self.finish(rid)
            self.assertEqual((state["status"], state["finished_requests"]), ("failed", 1))

    def test_early_abort_and_skipped_scores(self):
        tid = self.deploy("BF16")
        data = dict(
            name="stop",
            kind="quality",
            deployment_id=tid,
            dataset_id="starter-qa",
            dataset_revision="v1",
            sample_limit=5,
        )
        with patch("model_caliper.runner.score", side_effect=ValueError("adapter")):
            rid = self.client.post("/api/v1/tests", json=data).json()["id"]
            run = self.finish(rid)
            self.assertEqual(
                (run["status"], run["scoring_errors"], run["skipped_scoring"]), ("partial", 3, 2)
            )
            rid = self.client.post("/api/v1/tests", json={**data, "strict_scoring": True}).json()["id"]
            run = self.finish(rid)
            self.assertEqual((run["status"], run["finished_requests"]), ("failed", 1))
        with patch(
            "model_caliper.store.Store.record",
            side_effect=sqlite3.OperationalError("database or disk is full"),
        ):
            rid = self.client.post("/api/v1/tests", json=data).json()["id"]
            run = self.finish(rid)
            self.assertEqual(run["status"], "failed")
            self.assertIn("Database", run["error"])

    def test_thinking_modes_limits_and_legacy(self):
        tid = self.deploy("BF16", output_limit=4096, context_window=8192)
        plan = dict(
            name="mode",
            kind="performance",
            deployment_id=tid,
            prompt="hello",
            requests_per_level=1,
            concurrency=[1],
            warmup_requests=0,
        )
        for more in [dict(thinking_mode="off"), dict(max_output_tokens=8192)]:
            self.assertEqual(self.client.post("/api/v1/tests", json={**plan, **more}).status_code, 422)
        for enabled, mode in [(False, "default"), (True, "legacy_on")]:
            saved = self.client.post(
                "/api/v1/test-plans",
                json=dict(
                    kind="quality",
                    name="old",
                    dataset_id="starter-qa",
                    dataset_revision="v1",
                    enable_thinking=enabled,
                ),
            )
            self.assertEqual(saved.json()["settings"]["thinking_mode"], mode)

    def test_performance_visible_while_next_request_in_flight(self):
        import asyncio

        from model_caliper.streaming import measure

        gate = Event()
        calls = 0

        async def delayed(*args, **kw):
            nonlocal calls
            calls += 1
            if calls == 2:
                await asyncio.to_thread(gate.wait, 6)
            return await measure(*args, **kw)

        with patch("model_caliper.runner.measure", delayed):
            rid = self.client.post(
                "/api/v1/tests",
                json=dict(
                    name="durable",
                    kind="performance",
                    deployment_id=self.deploy("BF16"),
                    prompt="hello",
                    requests_per_level=3,
                    concurrency=[1],
                    warmup_requests=0,
                ),
            ).json()["id"]
            try:
                for _ in range(100):
                    run = self.client.get(f"/api/v1/runs/{rid}").json()
                    if run["finished_requests"] and run["in_flight"]:
                        break
                    sleep(0.03)
                self.assertEqual(
                    (run["status"], run["finished_requests"], run["returned"]), ("running", 1, 1)
                )
                with closing(sqlite3.connect(self.database)) as db:
                    self.assertEqual(
                        db.execute("SELECT count(*) FROM evidence WHERE run_id=?", (rid,)).fetchone()[0], 1
                    )
                    self.assertEqual(
                        db.execute("SELECT count(*) FROM metrics WHERE run_id=?", (rid,)).fetchone()[0], 0
                    )
            finally:
                gate.set()
            self.assertEqual(self.finish(rid)["status"], "completed")
            report = self.client.get(f"/api/v1/tests/{rid}/report").json()
            self.assertEqual([r["sequence"] for r in report["evidence"]], [1, 2, 3])
            self.assertEqual(report["performance"][0]["metric_version"], "v3")

    def test_direct_api_key_is_persisted_privately_and_metadata_is_optional(self):
        token = "fixture-only-direct-auth-78a4"
        replacement = "fixture-only-replacement-2c71"
        seen = []
        original_post = FixtureHandler.do_POST

        def capture_authorization(handler):
            seen.append(handler.headers.get("Authorization"))
            original_post(handler)

        self.enterContext(patch.object(FixtureHandler, "do_POST", capture_authorization))
        connection = {"name": "Minimal deployment", "endpoint": self.url, "served_model_id": "fixture-bf16"}
        path = "/api/v1/deployments"
        bad_key = "fixture-secret with invalid spaces"
        invalid = self.client.post(path, json={**connection, "api_key": bad_key})
        self.assertEqual(invalid.status_code, 422)
        self.assertNotIn(bad_key, invalid.text)
        mixed = self.client.post(
            path, json={**connection, "api_key": token, "api_key_env": "MODELCALIPER_KEY_TEST"}
        )
        self.assertEqual(mixed.status_code, 422)
        self.assertNotIn(token, mixed.text)

        response = self.client.post(path, json={**connection, "api_key": f" {token} "})
        self.assertEqual(response.status_code, 201, response.text)
        model = response.json()
        self.assertTrue(model["has_api_key"])
        self.assertNotIn("api_key", model)
        self.assertIsNone(model["precision"])
        self.assertIsNone(model["device_count"])
        self.assertNotIn(token.encode(), self.database.read_bytes())
        edit_path = f"{path}/{model['id']}"

        def run(client):
            response = client.post(
                "/api/v1/tests",
                json={
                    "kind": "quality",
                    "name": "Credential test",
                    "deployment_id": model["id"],
                    "dataset_id": "starter-qa",
                    "dataset_revision": "v1",
                    "sample_limit": 1,
                },
            )
            self.assertEqual(response.status_code, 202, response.text)
            run_id = response.json()["id"]
            self.assertEqual(self.finish(run_id)["status"], "completed")
            data = client.get(f"/api/v1/tests/{run_id}/export?format=json").text
            self.assertNotIn(token, data)
            self.assertNotIn(replacement, data)

        with TestClient(create_app(self.database)) as restarted:
            self.assertTrue(restarted.put(edit_path, json=connection).json()["has_api_key"])
            self.assertNotIn(token, restarted.get(path).text)
            different_origin = restarted.put(
                edit_path, json={**connection, "endpoint": "http://127.0.0.1:1/v1"}
            )
            self.assertEqual(different_origin.status_code, 422)
            run(restarted)
            updated = restarted.put(edit_path, json={**connection, "api_key": replacement})
            self.assertEqual(updated.status_code, 200, updated.text)
            self.assertNotIn(replacement, updated.text)
            run(restarted)
            removed = restarted.put(edit_path, json={**connection, "api_key": None})
            self.assertEqual(removed.status_code, 200, removed.text)
            self.assertFalse(removed.json()["has_api_key"])
            run(restarted)

        self.assertEqual(seen, [f"Bearer {token}", f"Bearer {replacement}", None])

    def test_saved_plans_persist_by_kind_without_binding_a_model_or_starting_a_run(self):
        path = "/api/v1/test-plans"

        def personal_plans(client, kind):
            return [plan for plan in client.get(path, params={"kind": kind}).json() if not plan["built_in"]]

        quality = {
            "kind": "quality",
            "name": "Repeated evaluation",
            "dataset_id": "starter-qa",
            "dataset_revision": "v1",
            "sample_limit": 2,
            "sample_seed": 0,
            "temperature": 0,
            "max_output_tokens": 65536,
            "request_deadline_s": 1800,
        }
        performance = {
            "kind": "performance",
            "name": "Capacity check",
            "prompt": "17 乘以 6",
            "concurrency": [1, 2],
            "requests_per_level": 3,
            "warmup_requests": 0,
            "max_output_tokens": 32768,
            "request_deadline_s": 1200,
        }
        saved = {}
        for settings in (quality, performance):
            response = self.client.post(path, json=settings)
            self.assertEqual(response.status_code, 201, response.text)
            record = response.json()
            saved[settings["kind"]] = record
            self.assertNotIn("deployment_id", record["settings"])
            for key, value in settings.items():
                self.assertEqual(record["settings"][key], value)

        self.assertEqual(self.client.post(path, json={**performance, "concurrency": [4]}).status_code, 422)
        self.assertEqual(
            self.client.post(path, json={**quality, "request_deadline_s": 1801}).status_code, 422
        )
        self.assertEqual(
            self.client.post(path, json={**quality, "deployment_id": self.deploy("BF16")}).status_code, 422
        )
        self.assertEqual(self.client.get("/api/v1/tests").json(), [])
        with TestClient(create_app(self.database)) as restarted:
            for kind, record in saved.items():
                self.assertEqual(personal_plans(restarted, kind), [record])
            started = restarted.post(
                "/api/v1/tests",
                json={
                    **saved["quality"]["settings"],
                    "deployment_id": self.deploy("INT4"),
                },
            )
            self.assertEqual(started.status_code, 202, started.text)
            run_id = started.json()["id"]
            finished = self.finish(run_id)
            self.assertEqual(finished["status"], "completed")
            self.assertEqual(finished["request_deadline_s"], 1800)
            report_url = f"/api/v1/tests/{run_id}/report"
            report = restarted.get(report_url)
            self.assertEqual(report.status_code, 200)
            plan_url = f"{path}/{saved['quality']['id']}"
            self.assertEqual(restarted.delete(plan_url).status_code, 204)
            self.assertEqual(restarted.delete(plan_url).status_code, 204)

        with TestClient(create_app(self.database)) as reopened:
            self.assertEqual(personal_plans(reopened, "quality"), [])
            self.assertEqual(personal_plans(reopened, "performance"), [saved["performance"]])
            self.assertEqual(reopened.get(report_url).json(), report.json())

    def test_bundled_natural_performance_keeps_the_same_measured_prompts_per_level(self):
        plans = self.client.get("/api/v1/test-plans", params={"kind": "performance"}).json()
        plan = next(row for row in plans if row["settings"]["dataset"] == "chinese32")
        self.assertTrue(plan["built_in"])
        original_post = FixtureHandler.do_POST
        sent = []

        def capture(handler):
            original = handler.rfile
            data = original.read(int(handler.headers["Content-Length"]))
            sent.append(json.loads(data))
            handler.rfile = BytesIO(data)
            try:
                original_post(handler)
            finally:
                handler.rfile = original

        self.enterContext(patch.object(FixtureHandler, "do_POST", capture))
        started = self.client.post(
            "/api/v1/tests", json={**plan["settings"], "deployment_id": self.deploy("BF16")}
        )
        self.assertEqual(started.status_code, 202, started.text)
        run_id = started.json()["id"]
        finished = self.finish(run_id)
        self.assertEqual((finished["status"], finished["finished_requests"]), ("completed", 64))
        report = self.client.get(f"/api/v1/tests/{run_id}/report").json()
        pool = json.loads((MATERIALS / "chinese32-v1.json").read_text(encoding="utf-8"))["prompts"]
        measured = [[{"role": "user", "content": row["prompt"]}] for row in pool]
        warmup = [{"role": "user", "content": "请只回复：就绪"}]
        self.assertEqual(
            [group["input_sha256"] for group in report["performance"]],
            [prompt_digest([warmup] * count + measured) for count in (1, 4)],
        )
        self.assertEqual(sum(row["messages"] == warmup and row["max_tokens"] == 32 for row in sent), 5)
        self.assertEqual(len(sent), 69)
        self.assertTrue(all(row["temperature"] == 0 and row["top_p"] == 1 for row in sent))

    def test_deleted_model_clears_credentials_but_retains_report_snapshot(self):
        deployment_id = self.deploy("BF16", api_key="fixture-only-model-delete")
        legacy = self.plan(candidate=deployment_id)
        settings = {
            "kind": "quality",
            "name": "Historical report",
            "deployment_id": deployment_id,
            "dataset_id": "starter-qa",
            "dataset_revision": "v1",
            "sample_limit": 1,
        }
        response = self.client.post("/api/v1/tests", json=settings)
        self.assertEqual(response.status_code, 202, response.text)
        run_id = response.json()["id"]
        self.assertEqual(self.finish(run_id)["status"], "completed")
        report_url = f"/api/v1/tests/{run_id}/report"
        original = self.client.get(report_url).json()

        path = f"/api/v1/deployments/{deployment_id}"
        self.assertEqual(self.client.delete(path).status_code, 204)
        self.assertEqual(self.client.delete(path).status_code, 204)
        self.assertNotIn(deployment_id, {row["id"] for row in self.client.get("/api/v1/deployments").json()})
        self.assertEqual(self.client.post("/api/v1/tests", json=settings).status_code, 404)
        self.assertEqual(self.client.get(report_url).json(), original)
        self.assertEqual(self.client.get(f"/api/v1/experiments/{legacy}").status_code, 200)
        self.assertEqual(self.client.post(f"/api/v1/experiments/{legacy}/runs", json={}).status_code, 422)
        with closing(sqlite3.connect(self.database)) as connection:
            self.assertIsNone(
                connection.execute(
                    "SELECT 1 FROM deployment_credentials WHERE deployment_id = ?",
                    (deployment_id,),
                ).fetchone()
            )

    def test_multi_dataset_runs_pair_repeated_case_ids_and_freeze_edited_models(self):
        selections = []
        for identifier, prompt, expected in (
            ("arithmetic", "17 乘以 6", "102"),
            ("retrieval", "北门代号", "J2"),
        ):
            imported = self.client.post(
                "/api/v1/datasets",
                json={
                    "id": identifier,
                    "revision": "v1",
                    "cases": [{"id": "shared", "prompt": prompt, "expected": expected}],
                },
            )
            self.assertEqual(imported.status_code, 201, imported.text)
            selections.append({"dataset_id": identifier, "dataset_revision": "v1"})

        deployment_id = self.deploy("BF16")
        settings = {
            "kind": "quality",
            "name": "Two benchmarks",
            "deployment_id": deployment_id,
            "datasets": selections,
        }
        self.assertEqual(
            self.client.post("/api/v1/tests", json={**settings, "datasets": selections * 2}).status_code, 422
        )

        def run_quality():
            response = self.client.post("/api/v1/tests", json=settings)
            self.assertEqual(response.status_code, 202, response.text)
            run_id = response.json()["id"]
            self.assertEqual(self.finish(run_id)["status"], "completed")
            return run_id

        baseline = run_quality()
        (model,) = self.client.get("/api/v1/deployments").json()
        payload = {
            key: value for key, value in model.items() if key not in {"id", "created_at", "has_api_key"}
        }
        edited = self.client.put(
            f"/api/v1/deployments/{deployment_id}",
            json={
                **payload,
                "name": "Edited",
                "precision": "INT4",
                "served_model_id": "fixture-int4",
            },
        )
        self.assertEqual(edited.status_code, 200, edited.text)
        self.assertEqual(edited.json()["created_at"], model["created_at"])
        self.assertEqual(edited.json()["id"], deployment_id)
        candidate = run_quality()
        baseline_report = self.client.get(f"/api/v1/tests/{baseline}/report").json()
        candidate_report = self.client.get(f"/api/v1/tests/{candidate}/report").json()
        self.assertEqual(baseline_report["run"]["test"]["deployment"]["name"], "BF16")
        self.assertEqual(candidate_report["run"]["test"]["deployment"]["name"], "Edited")
        self.assertEqual([case["id"] for case in candidate_report["cases"]], ["shared", "shared"])
        self.assertEqual([case["dataset_index"] for case in candidate_report["cases"]], [0, 1])
        self.assertEqual(
            [case["result"]["observation"]["answer"] for case in candidate_report["cases"]], ["102", "R7"]
        )
        self.assertEqual([group["correct_cases"] for group in candidate_report["datasets"]], [1, 0])

        comparison = self.client.get("/api/v1/tests/compare", params={"left": baseline, "right": candidate})
        self.assertEqual(comparison.status_code, 200, comparison.text)
        self.assertEqual([group["quality"]["regressions"] for group in comparison.json()["datasets"]], [0, 1])
        self.assertIn("retrieval,v1", self.client.get(f"/api/v1/tests/{candidate}/export?format=csv").text)
        html = self.client.get(
            "/api/v1/tests/compare/export", params={"left": baseline, "right": candidate, "format": "html"}
        )
        self.assertEqual(html.status_code, 200)
        self.assertIn("retrieval / v1", html.text)

    def test_real_http_sse_integration_paired_report_and_downloads(self):
        experiment = self.plan()
        path = f"/api/v1/experiments/{experiment}/runs"
        started = self.client.post(path, json={"mode": "quick"})
        self.assertEqual(started.status_code, 202, started.text)
        self.assertEqual(self.client.post(path, json={}).status_code, 409)
        run_id = started.json()["id"]
        run = self.finish(run_id)
        self.assertEqual(run["status"], "completed", run)
        self.assertEqual((run["finished_requests"], run["planned_requests"]), (60, 60))
        self.assertTrue(run["simulated"])

        report_url = f"/api/v1/runs/{run_id}/report"
        report = self.client.get(report_url).json()
        self.assertEqual(report["quality"]["paired_cases"], 6)
        self.assertEqual(report["quality"]["regressions"], 1)
        self.assertEqual(report["quality"]["baseline_correct"], 6)
        self.assertEqual(report["quality"]["candidate_correct"], 5)
        self.assertEqual(len(report["performance"]), 12)
        self.assertTrue(all(group["output_tokens_per_s"] > 0 for group in report["performance"]))
        self.assertTrue(
            all(
                row["baseline"]["observation"]["ttft_ms"] < row["baseline"]["observation"]["first_answer_ms"]
                for row in report["cases"]
            )
        )
        self.assertEqual([entry["outcome"] for entry in report["limits"]], ["failed", "passed"])
        exported = self.client.get(f"/api/v1/runs/{run_id}/export?format=html")
        self.assertIn("模拟兼容接口结果", exported.text)
        self.assertIn("逐题结果", exported.text)
        self.assertIn("性能对照", exported.text)
        csv = self.client.get(f"/api/v1/runs/{run_id}/export?format=csv").text
        self.assertIn("retrieve-code", csv)
        self.assertIn("R7", csv)
        self.assertEqual(self.client.get(f"/api/v1/experiments/{experiment}").json()["status"], "planned")

        with TestClient(create_app(self.database)) as restarted:
            self.assertEqual(restarted.get(report_url).json(), report)

    def test_failure_and_missing_usage_are_distinct_from_wrong_answer(self):
        candidate = self.deploy("INT4", served_model_id="rejected-model")
        experiment = self.plan(candidate)
        started = self.client.post(f"/api/v1/experiments/{experiment}/runs", json={}).json()
        self.assertEqual(self.finish(started["id"])["status"], "partial")
        report = self.client.get(f"/api/v1/runs/{started['id']}/report").json()
        self.assertEqual(report["quality"]["paired_cases"], 0)
        self.assertIsNone(report["quality"]["paired_drop_pp"])
        self.assertIsNone(report["cases"][0]["candidate"]["correct"])
        self.assertEqual(report["cases"][0]["candidate"]["observation"]["http_status"], 400)
        self.assertEqual(report["limits"][0]["outcome"], "insufficient")

    def test_unknown_dataset_credential_and_duplicate_revision_are_rejected(self):
        draft = self.plan(dataset_id="not-imported")
        self.assertEqual(self.client.post(f"/api/v1/experiments/{draft}/runs", json={}).status_code, 422)
        candidate = self.deploy("INT4", api_key_env="MODELCALIPER_KEY_INTENTIONALLY_UNCONFIGURED")
        plan = self.plan(candidate)
        self.assertEqual(self.client.post(f"/api/v1/experiments/{plan}/runs", json={}).status_code, 422)
        draft = {"id": "business", "revision": "v1", "cases": [{"id": "q1", "prompt": "?", "expected": "1"}]}
        self.assertEqual(self.client.post("/api/v1/datasets", json=draft).status_code, 201)
        self.assertEqual(self.client.post("/api/v1/datasets", json=draft).status_code, 409)

    def test_expired_worker_lease_marks_run_interrupted(self):
        plan = self.plan()
        started = self.client.post(f"/api/v1/experiments/{plan}/runs", json={}).json()
        with closing(sqlite3.connect(self.database)) as db, db:
            db.execute("UPDATE runs SET lease_until = 0 WHERE id = ?", (started["id"],))
        run = self.client.get(f"/api/v1/runs/{started['id']}").json()
        self.assertEqual(run["status"], "interrupted")
        self.assertIsNotNone(run["finished_at"])

    def create_test(self, kind, deployment, **overrides):
        settings = {
            "kind": kind,
            "name": kind + " standalone",
            "deployment_id": deployment,
            "request_deadline_s": 3,
            "max_output_tokens": 128,
        }
        if kind == "quality":
            settings.update(dataset_id="starter-qa", dataset_revision="v1", sample_limit=3)
        else:
            settings.update(prompt="17 乘以 6", concurrency=[1, 2], requests_per_level=4, warmup_requests=1)
        settings.update(overrides)
        response = self.client.post("/api/v1/tests", json=settings)
        self.assertEqual(response.status_code, 202, response.text)
        run_id = response.json()["id"]
        self.assertEqual(self.finish(run_id)["status"], "completed")
        return run_id

    def test_independent_quality_runs_can_be_paired_after_execution(self):
        a = self.create_test("quality", self.deploy("BF16"))
        b = self.create_test("quality", self.deploy("INT4"))
        result = self.client.get(f"/api/v1/tests/{a}/report").json()
        self.assertEqual((result["scored_cases"], result["correct_cases"]), (3, 3))
        self.assertEqual(result["performance"], [])
        self.assertEqual(result["run"]["finished_requests"], 3)
        response = self.client.get("/api/v1/tests/compare", params={"left": a, "right": b})
        self.assertEqual(response.status_code, 200, response.text)
        comparison = response.json()
        self.assertEqual(comparison["quality"]["regressions"], 1)
        self.assertEqual(comparison["quality"]["paired_cases"], 3)
        self.assertEqual(comparison["cases"][2]["candidate"]["observation"]["answer"], "R7")
        self.assertEqual(len(self.client.get("/api/v1/tests").json()), 2)
        self.assertEqual(self.client.get("/api/v1/experiments").json(), [])
        self.assertIn("模型评估", self.client.get(f"/api/v1/tests/{a}/export?format=html").text)

    @skipUnless(evalscope_installed(), "Requires the optional EvalScope runtime")
    def test_subset_sampling_and_generation_are_frozen_for_comparison(self):
        option = next(
            row for row in self.client.get("/api/v1/datasets").json() if row["id"] == "evalscope-arc"
        )
        cases = [
            Case(
                id=f"{subset}-{index:04d}",
                prompt="17 乘以 6",
                expected="A",
                choices=["102", "101"],
                scorer="evalscope-arc",
            )
            for subset in ("ARC-Easy", "ARC-Challenge")
            for index in range(1, 7)
        ]
        dataset = Dataset.freeze(DatasetInput(id=option["id"], revision=option["revision"], cases=cases))
        settings = {
            "dataset_id": option["id"],
            "dataset_revision": option["revision"],
            "subsets": ["ARC-Challenge"],
            "sample_limit": 2,
            "sample_seed": 17,
            "temperature": 0,
            "top_p": 0.9,
            "seed": 0,
        }
        with (
            patch("model_caliper.runner.load_benchmark", return_value=dataset) as load,
            patch(
                "model_caliper.runner.score",
                return_value=True,
            ),
        ):
            deployment = self.deploy("BF16")
            invalid = self.client.post(
                "/api/v1/tests",
                json={
                    "kind": "quality",
                    "name": "Invalid subset",
                    "deployment_id": deployment,
                    **(settings | {"subsets": ["missing"]}),
                },
            )
            self.assertEqual(invalid.status_code, 422)
            load.assert_not_called()
            a = self.create_test("quality", deployment, **settings)
            b = self.create_test("quality", deployment, **settings)
            c = self.create_test("quality", deployment, **(settings | {"top_p": 0.8}))

        report = self.client.get(f"/api/v1/tests/{a}/report").json()
        self.assertEqual([case["subset"] for case in report["cases"]], ["ARC-Challenge"] * 2)
        self.assertEqual(
            [case["id"] for case in report["cases"]], ["ARC-Challenge-0004", "ARC-Challenge-0005"]
        )
        self.assertEqual(report["run"]["test"]["settings"]["seed"], 0)
        comparison = self.client.get("/api/v1/tests/compare", params={"left": a, "right": b})
        self.assertEqual(comparison.status_code, 200, comparison.text)
        self.assertEqual(comparison.json()["quality"]["paired_cases"], 2)
        self.assertEqual(
            self.client.get("/api/v1/tests/compare", params={"left": a, "right": c}).status_code, 422
        )

    @skipUnless(evalscope_installed(), "Requires the optional EvalScope runtime")
    def test_official_catalog_loads_on_start_and_reports_use_only_saved_samples(self):
        started_loading, resume_loading = Event(), Event()
        endpoint = self.deploy("BF16")
        with (
            patch("model_caliper.runner.require_evalscope"),
            patch("model_caliper.runner.load_benchmark") as load,
        ):
            catalog = self.client.get("/api/v1/datasets", params={"hub": "huggingface"}).json()
            official = next(row for row in catalog if row["id"] == "evalscope-arc-easy")
            self.assertTrue(official["managed"])
            self.assertIsNone(official["sha256"])
            load.assert_not_called()

            def prepare(benchmark):
                self.assertEqual(benchmark.hub, "huggingface")
                self.assertEqual(benchmark.subsets, ("ARC-Easy",))
                started_loading.set()
                if not resume_loading.wait(5):
                    raise RuntimeError("Test did not release loading")
                return Dataset.freeze(
                    DatasetInput(
                        id=official["id"],
                        revision=official["revision"],
                        source=official["source"],
                        cases=[
                            Case(id="arc-001", prompt="17 乘以 6", expected="102"),
                            Case(id="arc-002", prompt="24 件物品", expected="15"),
                        ],
                    )
                )

            load.side_effect = prepare
            spec = {
                "kind": "quality",
                "name": "On-demand",
                "deployment_id": endpoint,
                "dataset_id": official["id"],
                "dataset_revision": official["revision"],
                "sample_limit": 1,
            }
            try:
                response = self.client.post("/api/v1/tests", json=spec)
                self.assertEqual(response.status_code, 202, response.text)
                self.assertTrue(started_loading.wait(5))
                run_id = response.json()["id"]
                waiting = self.client.get(f"/api/v1/runs/{run_id}").json()
                self.assertEqual(waiting["phase"], "loading_dataset")
                self.assertEqual(self.client.post("/api/v1/tests", json=spec).status_code, 409)
            finally:
                resume_loading.set()
            self.assertEqual(self.finish(run_id)["status"], "completed")
            load.assert_called_once()

        with closing(sqlite3.connect(self.database)) as db:
            self.assertEqual(db.execute("SELECT name FROM datasets").fetchall(), [("starter-qa",)])
        with (
            TestClient(create_app(self.database)) as restarted,
            patch(
                "model_caliper.runner.load_benchmark",
                side_effect=AssertionError("Report must not reload data"),
            ),
        ):
            report = restarted.get(f"/api/v1/tests/{run_id}/report").json()
        self.assertEqual(report["run"]["dataset"]["revision"], official["revision"])
        self.assertEqual([sample["id"] for sample in report["cases"]], ["arc-001"])
        self.assertEqual(report["cases"][0]["result"]["observation"]["answer"], "102")

    @skipUnless(evalscope_installed(), "Requires the optional EvalScope runtime")
    def test_failed_official_load_records_no_model_requests_and_can_be_retried(self):
        endpoint = self.deploy("BF16")
        official = next(
            row for row in self.client.get("/api/v1/datasets").json() if row["id"] == "evalscope-gsm8k"
        )
        spec = {
            "kind": "quality",
            "name": "Download failure",
            "deployment_id": endpoint,
            "dataset_id": official["id"],
            "dataset_revision": official["revision"],
            "sample_limit": 1,
        }
        with (
            patch("model_caliper.runner.require_evalscope"),
            patch(
                "model_caliper.runner.load_benchmark",
                side_effect=OSError("offline"),
            ),
            self.assertLogs("model_caliper.runner", level="ERROR"),
        ):
            response = self.client.post("/api/v1/tests", json=spec)
            self.assertEqual(response.status_code, 202, response.text)
            run_id = response.json()["id"]
            state = self.finish(run_id)
            self.assertEqual((state["status"], state["finished_requests"]), ("failed", 0))
            self.assertIn("无法加载 EvalScope 题库", state["error"])
            report = self.client.get(f"/api/v1/tests/{run_id}/report").json()
            self.assertEqual(report["cases"], [])
            self.assertEqual(report["evidence"], [])
        recovered = Dataset.freeze(
            DatasetInput(
                id=official["id"],
                revision=official["revision"],
                source=official["source"],
                cases=[Case(id="main-0001", prompt="17 乘以 6", expected="102")],
            )
        )
        with (
            patch("model_caliper.runner.require_evalscope"),
            patch(
                "model_caliper.runner.load_benchmark",
                return_value=recovered,
            ),
        ):
            retry = self.client.post("/api/v1/tests", json=spec)
            self.assertEqual(retry.status_code, 202, retry.text)
            self.assertEqual(self.finish(retry.json()["id"])["status"], "completed")

    def test_parallel_json_evaluation_preserves_sample_order_and_repeats(self):
        deployment = self.deploy("BF16")
        run = self.create_test(
            "quality",
            deployment,
            stream=False,
            eval_batch_size=4,
            repeats=2,
            max_output_tokens=None,
            limit_scope="subset",
        )
        report = self.client.get(f"/api/v1/tests/{run}/report").json()
        self.assertEqual(report["run"]["finished_requests"], 6)
        self.assertEqual(report["correct_cases"], 6)
        ids = [case["id"] for case in report["cases"]]
        self.assertEqual(ids[::2], ids[1::2])
        self.assertTrue(all(row["result"]["observation"]["ttft_ms"] is None for row in report["cases"]))

    def test_independent_performance_needs_no_dataset_and_aligns_common_levels(self):
        a = self.create_test("performance", self.deploy("BF16"))
        b = self.create_test("performance", self.deploy("INT4"), concurrency=[2, 4])
        report = self.client.get(f"/api/v1/tests/{a}/report").json()
        self.assertIsNone(report["run"]["dataset"])
        self.assertEqual(report["cases"], [])
        self.assertEqual(report["run"]["finished_requests"], 8)
        self.assertEqual(report["performance"][0]["warmup_outcomes"], {"ok": 1})
        compare = self.client.get("/api/v1/tests/compare", params={"left": a, "right": b}).json()
        self.assertEqual([level["concurrency"] for level in compare["levels"]], [2])
        self.assertEqual(compare["left_only_levels"], [1])
        self.assertEqual(compare["right_only_levels"], [4])
        self.assertIn("P95 首正文 ms", self.client.get(f"/api/v1/tests/{a}/export?format=csv").text)

    def test_builtin_reference_plans_start_without_a_tokenizer_and_use_scheduled_warmups(self):
        deployment = self.deploy("BF16")
        plans = self.client.get("/api/v1/test-plans", params={"kind": "performance"}).json()
        references = [plan["settings"] for plan in plans if plan["settings"]["dataset"] == "reference_corpus"]
        self.assertEqual(len(references), 2)
        for settings in references:
            target = settings["max_prompt_length"]
            with self.subTest(target=target):
                started = self.client.post("/api/v1/tests", json={**settings, "deployment_id": deployment})
                self.assertEqual(started.status_code, 202, started.text)
                run_id = started.json()["id"]
                finished = self.finish(run_id)
                self.assertEqual((finished["status"], finished["finished_requests"]), ("completed", 56))
                report = self.client.get(f"/api/v1/tests/{run_id}/report").json()
                groups = report["performance"]
                self.assertEqual(
                    [group["warmup_outcomes"] for group in groups], [{"ok": 1}, {"ok": 4}, {"ok": 8}]
                )
                self.assertEqual([group["planned"] for group in groups], [8, 16, 32])
                self.assertTrue(all(group["reference_sizing"] == "warmup" for group in groups))
                self.assertTrue(all(group["mean_prompt_tokens"] == target for group in groups))
                self.assertTrue(all(group["input_sha256"] for group in groups))

    def test_reference_corpus_estimates_without_warmup_usage(self):
        for request_usage, warmups in ((False, 1), (True, 0)):
            with self.subTest(request_usage=request_usage, warmups=warmups):
                deployment = self.deploy("BF16", request_usage=request_usage)
                run_id = self.create_test(
                    "performance",
                    deployment,
                    dataset="reference_corpus",
                    prompt=None,
                    concurrency=[1],
                    requests_per_level=1,
                    max_prompt_length=512,
                    warmup_requests=warmups,
                )
                report = self.client.get(f"/api/v1/tests/{run_id}/report").json()
                (group,) = report["performance"]
                self.assertEqual(group["reference_sizing"], "estimate")
                self.assertEqual(group["warmup_outcomes"], {"ok": 1} if warmups else {})
                self.assertEqual(group["mean_prompt_tokens"], 128 if request_usage else None)
                self.assertIn("按字符估算", self.client.get(f"/api/v1/tests/{run_id}/export?format=csv").text)

    def test_performance_uses_varied_prompts_counts_and_rate(self):
        seen = []
        dispatched = []
        original = FixtureHandler.do_POST

        async def record_dispatch(*args, **kwargs):
            # Rate limiting controls dispatch, not when the server finishes reading the body.
            dispatched.append(perf_counter())
            return await measure(*args, **kwargs)

        def capture(handler):
            raw = handler.rfile.read(int(handler.headers["Content-Length"]))
            seen.append(json.loads(raw))
            saved_stream = handler.rfile
            try:
                handler.rfile = BytesIO(raw)
                original(handler)
            finally:
                handler.rfile = saved_stream

        endpoint = self.deploy("BF16")
        with (
            patch.object(FixtureHandler, "do_POST", capture),
            patch("model_caliper.runner.measure", record_dispatch),
        ):
            run_id = self.create_test(
                "performance",
                endpoint,
                dataset="line_by_line",
                prompt="17 乘以 6\n24 件物品\nDiscard the longer sample",
                max_prompt_length=7,
                concurrency=[1, 2],
                requests_per_level=[2, 3],
                warmup_requests=0,
                request_rate=10,
                rate_mode="fixed",
                min_output_tokens=2,
            )
        report = self.client.get(f"/api/v1/tests/{run_id}/report").json()
        self.assertEqual(report["run"]["finished_requests"], 5)
        self.assertEqual([row["planned"] for row in report["performance"]], [2, 3])
        self.assertTrue(all(row["input_sha256"] for row in report["performance"]))
        self.assertEqual(len(dispatched), 5)
        for index in (1, 3, 4):
            self.assertGreaterEqual(dispatched[index] - dispatched[index - 1], 0.095)
        prompts = [payload["messages"][0]["content"] for payload in seen]
        self.assertEqual(prompts, ["17 乘以 6", "24 件物品", "17 乘以 6", "24 件物品", "17 乘以 6"])
        self.assertTrue(all(payload["min_tokens"] == 2 for payload in seen))

    def test_comparison_rejects_different_settings_and_kinds(self):
        endpoint = self.deploy("BF16")
        a = self.create_test("quality", endpoint, sample_limit=1)
        b = self.create_test("quality", endpoint, sample_limit=2)
        c = self.create_test("performance", endpoint, concurrency=[1], requests_per_level=1)
        for right in (a, b, c):
            with self.subTest(right=right):
                response = self.client.get("/api/v1/tests/compare", params={"left": a, "right": right})
                self.assertEqual(response.status_code, 422, response.text)
