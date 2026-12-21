from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, skipUnless
from unittest.mock import patch
from uuid import NAMESPACE_URL, uuid4, uuid5

from fastapi.testclient import TestClient

from model_caliper.api import create_app
from model_caliper.datasets import Case
from model_caliper.evalscope_bridge import evalscope_installed
from model_caliper.humaneval import sandbox_available
from model_caliper.performance_workload import prepare_load_inputs
from model_caliper.test_config import DatasetSelection, PerformancePlan, QualityPlan

DEPLOYMENT = {
    "name": "Baseline",
    "endpoint": "https://fixture.example/v1",
    "served_model_id": "fixture",
    "model_name": "Fixture",
    "model_revision": "checkpoint-1",
    "precision": "BF16",
    "runtime": "runtime 1",
    "device_type": "Device X",
    "device_count": 1,
    "tokenizer_revision": "tokenizer-1",
    "chat_template_sha256": "a" * 64,
}


class PlanningTests(TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.database = Path(temp.name) / "test.sqlite3"
        self.client = self.enterContext(TestClient(create_app(self.database)))

    def register(self, **changes):
        response = self.client.post("/api/v1/deployments", json={**DEPLOYMENT, **changes})
        self.assertEqual(response.status_code, 201, response.text)
        return response.json()

    def plan(self, baseline, candidate, **changes):
        return self.client.post(
            "/api/v1/experiments",
            json={
                "name": "Controlled comparison",
                "purpose": "quantization",
                "dataset_id": "test-answers",
                "dataset_revision": "v1",
                "baseline_id": baseline,
                "candidate_id": candidate,
                **changes,
            },
        )

    def test_quantization_plan_and_snapshots_survive_a_restart(self):
        baseline = self.register()
        candidate = self.register(name="Candidate", precision="INT4")
        response = self.plan(baseline["id"], candidate["id"])
        self.assertEqual(response.status_code, 201, response.text)
        experiment = response.json()
        self.assertEqual(experiment["status"], "planned")
        self.assertEqual(experiment["comparison"]["status"], "aligned_on_declared_fields")
        self.assertEqual(
            experiment["comparison"]["differences"],
            [{"field": "precision", "baseline": "BF16", "candidate": "INT4", "expected": True}],
        )
        self.assertEqual(experiment["baseline"], baseline)
        self.assertEqual(experiment["candidate"], candidate)
        self.assertEqual([row["concurrency"] for row in experiment["workloads"]], [[1, 2, 4], [1, 2, 4]])

        with TestClient(create_app(self.database)) as restarted:
            self.assertEqual(restarted.get("/api/v1/experiments/" + experiment["id"]).json(), experiment)
            self.assertEqual(restarted.get("/api/v1/experiments").json(), [experiment])
            self.assertEqual(len(restarted.get("/api/v1/deployments").json()), 2)

    def test_unknown_identity_or_hardware_changes_require_review(self):
        baseline = self.register()
        candidate = self.register(precision="INT4", device_count=2, tokenizer_revision=None)
        result = self.plan(baseline["id"], candidate["id"]).json()["comparison"]
        self.assertEqual(result["status"], "review_required")
        self.assertIn("tokenizer_revision", result["missing_fields"])
        self.assertTrue(
            any(row["field"] == "device_count" and not row["expected"] for row in result["differences"])
        )

    def test_devices_and_combined_deployment_modes(self):
        baseline = self.register()
        candidate = self.register(device_count=2)
        controlled = self.plan(baseline["id"], candidate["id"], purpose="devices").json()
        combined = self.plan(baseline["id"], candidate["id"], purpose="deployment").json()
        self.assertEqual(controlled["comparison"]["status"], "aligned_on_declared_fields")
        self.assertEqual(combined["comparison"]["status"], "deployment_only")

    def test_invalid_references_and_secret_bearing_endpoints_are_rejected(self):
        baseline = self.register()
        self.assertEqual(self.plan(baseline["id"], baseline["id"]).status_code, 422)
        self.assertEqual(self.plan(baseline["id"], str(uuid4())).status_code, 404)
        for endpoint in (
            "https://user:password@fixture.example/v1",
            "https://fixture.example/v1?key=value",
            "https://fixture.example/v1#detail",
        ):
            with self.subTest(endpoint=endpoint):
                response = self.client.post(
                    "/api/v1/deployments",
                    json={
                        **DEPLOYMENT,
                        "endpoint": endpoint,
                    },
                )
                self.assertEqual(response.status_code, 422)
        self.assertEqual([baseline], self.client.get("/api/v1/deployments").json())
        self.assertEqual([], self.client.get("/api/v1/experiments").json())

    def test_builtin_performance_presets_are_protected_and_can_be_copied(self):
        path = "/api/v1/test-plans"
        plans = self.client.get(path, params={"kind": "performance"}).json()
        self.assertEqual(len(plans), 4)
        self.assertTrue(all(plan["built_in"] for plan in plans))
        self.assertEqual([plan["settings"]["max_prompt_length"] for plan in plans[:2]], [512, 8192])
        self.assertEqual([plan["settings"]["warmup_requests"] for plan in plans[:2]], [[1, 4, 8], [1, 4, 8]])
        for plan, (dataset, tokens, levels, counts, warmups) in zip(
            plans,
            [
                ("reference_corpus", 128, [1, 4, 8], [8, 16, 32], [1, 4, 8]),
                ("reference_corpus", 512, [1, 4, 8], [8, 16, 32], [1, 4, 8]),
                ("real40_en", 8192, [1, 4], 40, [1, 4]),
                ("chinese32", 8192, [1, 4], 32, [1, 4]),
            ],
            strict=True,
        ):
            s = plan["settings"]
            self.assertEqual(
                (
                    s["dataset"],
                    s["max_output_tokens"],
                    s["concurrency"],
                    s["requests_per_level"],
                    s["warmup_requests"],
                ),
                (dataset, tokens, levels, counts, warmups),
            )
            self.assertEqual(
                (s["request_deadline_s"], s["thinking_mode"], s["temperature"], s["top_p"]),
                (900, "default", 0, 1),
            )
            self.assertIsNone(s["min_output_tokens"])
            self.assertIsNone(s["request_rate"])
            self.assertIsNone(s["thinking_budget"])
            self.assertIsNone(s["reasoning_effort"])
            self.assertEqual(
                len(prepare_load_inputs(PerformancePlan.model_validate(s))),
                (max(counts) if isinstance(counts, list) else counts) + max(warmups),
            )
        original, *_ = plans
        self.assertEqual(self.client.delete(path + "/" + original["id"]).status_code, 403)
        copy = self.client.post(path, json={**original["settings"], "name": "Local copy"})
        self.assertEqual(copy.status_code, 201, copy.text)
        self.assertFalse(copy.json()["built_in"])
        self.assertNotEqual(copy.json()["id"], original["id"])
        self.assertEqual(self.client.delete(path + "/" + copy.json()["id"]).status_code, 204)
        self.assertEqual(self.client.get(path, params={"kind": "performance"}).json(), plans)

    @skipUnless(evalscope_installed(), "official benchmark catalog is optional")
    def test_builtin_quality_presets_match_source_and_block_deletion(self):
        path = "/api/v1/test-plans"
        model_scope = self.client.get(path, params={"kind": "quality", "hub": "modelscope"}).json()
        hf = self.client.get(path, params={"kind": "quality", "hub": "huggingface"}).json()
        self.assertEqual((len(model_scope), len(hf)), (3, 0))
        code = sandbox_available()
        self.assertEqual(
            [item["sample_limit"] for item in model_scope[0]["settings"]["datasets"]],
            [20, 10, 20, 10] + ([10] if code else []),
        )
        self.assertEqual(
            [item["sample_limit"] for item in model_scope[1]["settings"]["datasets"]],
            [300, 198, 200, 30] + ([164] if code else []),
        )
        self.assertTrue(model_scope[1]["settings"]["datasets"][0]["stratified"])
        self.assertEqual(
            [item["sample_limit"] for item in model_scope[2]["settings"]["datasets"]],
            [None] * (5 if code else 4),
        )
        for plan in model_scope:
            s = plan["settings"]
            self.assertEqual(
                (s["max_output_tokens"], s["request_deadline_s"], s["thinking_mode"]), (16384, 900, "default")
            )
            self.assertEqual(
                (
                    s["sample_seed"],
                    s["seed"],
                    s["temperature"],
                    s["stream"],
                    s["eval_batch_size"],
                    s["repeats"],
                ),
                (17, 17, 0, True, 1, 1),
            )
            self.assertIsNone(s["thinking_budget"])
            self.assertIsNone(s["reasoning_effort"])
            self.assertIsNone(s["sample_limit"])
        self.assertTrue(
            all(plan["settings"]["datasets"][3]["dataset_id"] == "evalscope-aime25" for plan in model_scope)
        )
        for hub in ("modelscope", "huggingface"):
            datasets = self.client.get("/api/v1/datasets", params={"hub": hub}).json()
            self.assertTrue(
                any(dataset["id"] == "evalscope-aime25" and dataset["runnable"] for dataset in datasets)
            )
        self.assertEqual(self.client.delete(path + "/" + model_scope[0]["id"]).status_code, 403)

    def test_preset_versions_protect_old_ids_and_preserve_personal_budgets(self):
        path = "/api/v1/test-plans"
        for key in (
            "quantization-smoke",
            "quantization-text-initial",
            "quantization-text-full",
            "performance-short",
            "performance-document",
            "performance-real40",
            "performance-chinese32",
        ):
            for version in (
                (1, 2, 3) if key == "performance-real40" or key.startswith("quantization-") else (1, 2)
            ):
                identifier = uuid5(NAMESPACE_URL, f"urn:modelcaliper:built-in:v{version}:{key}")
                self.assertEqual(self.client.delete(f"{path}/{identifier}").status_code, 403)
        personal = self.client.post(
            path,
            json=dict(
                kind="quality",
                name="量化快筛 · 60题",
                dataset_id="starter-qa",
                dataset_revision="v1",
                max_output_tokens=4096,
            ),
        )
        self.assertEqual(personal.status_code, 201)
        plans = self.client.get(path, params={"kind": "quality"}).json()
        saved = next(p for p in plans if p["id"] == personal.json()["id"])
        self.assertFalse(saved["built_in"])
        self.assertEqual(saved["settings"]["max_output_tokens"], 4096)

    def test_dataset_sampling_is_deterministic_and_stratified(self):
        selection = DatasetSelection(
            dataset_id="fixture", dataset_revision="v1", sample_limit=5, stratified=True
        )
        plan = QualityPlan(name="Balanced", datasets=(selection,), sample_seed=17)
        cases = [
            Case(
                id=f"{'large' if i < 8 else 'small'}-{i}",
                scorer="evalscope-mmlu_pro",
                prompt="Question",
                expected="Answer",
            )
            for i in range(10)
        ]
        samples = plan.dataset_samples(selection, cases)
        self.assertEqual(len(samples), 5)
        self.assertEqual(sum(case.subset_name == "small" for case in samples), 1)
        self.assertEqual(plan.dataset_samples(selection, cases), samples)

    @skipUnless(evalscope_installed(), "reference packing uses the optional tokenizer helper")
    def test_reference_corpus_reserves_disjoint_warmup_prompts_at_target_length(self):
        class CharacterTokenizer:
            def encode(self, text, **_):
                return list(map(ord, text))

            def decode(self, tokens, **_):
                return "".join(map(chr, tokens))

            def apply_chat_template(self, messages, **_):
                return self.encode("<user>" + messages[0]["content"] + "<assistant>")

        plan = PerformancePlan(
            name="Reference",
            dataset="reference_corpus",
            concurrency=(1, 4),
            requests_per_level=(8, 16),
            warmup_requests=(1, 4),
            max_prompt_length=512,
            tokenizer_path="test-fixture",
        )
        tokenizer = CharacterTokenizer()
        with patch("model_caliper.performance_workload.local_tokenizer", return_value=tokenizer):
            inputs = prepare_load_inputs(plan)
        self.assertEqual(len(inputs), 20)
        self.assertEqual(len({messages[0]["content"] for messages in inputs}), 20)
        self.assertTrue(
            all(496 <= len(tokenizer.apply_chat_template(messages)) <= 512 for messages in inputs)
        )
