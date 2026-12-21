from unittest import TestCase, skipUnless
from unittest.mock import patch

from model_caliper.builtin_plans import built_in_plans
from model_caliper.catalog import catalog
from model_caliper.datasets import Case, score
from model_caliper.evalscope_bridge import evalscope_installed, scoring_adapter
from model_caliper.humaneval import check_solution, sandbox_available

PROBLEM = {
    "entry_point": "add",
    "prompt": 'def add(a, b):\n    """Return the sum."""\n',
    "test": "def check(candidate):\n    assert candidate(1, 2) == 3\n    assert candidate(-2, 2) == 0",
    "task_id": "fixture",
}


@skipUnless(evalscope_installed(), "Requires benchmark adapters")
class HumanEvalTests(TestCase):
    def test_both_sources_and_legacy_presets(self):
        self.addCleanup(catalog.cache_clear)
        for enabled in (False, True):
            with patch("model_caliper.catalog.sandbox_available", return_value=enabled):
                catalog.cache_clear()
                for hub in ("modelscope", "huggingface"):
                    entry = next(e for e in catalog(hub).values() if e.option.benchmark == "humaneval")
                    self.assertEqual(entry.option.runnable, enabled)
                    self.assertEqual(entry.option.case_count, 164)
                    self.assertEqual(entry.download_source.hub, hub)
                    if enabled:
                        self.assertEqual(entry.benchmark.primary_metric, "accuracy")
                    else:
                        self.assertIn("wasi-python", entry.option.unavailable_reason)
                plans = built_in_plans("quality", "modelscope")
                self.assertEqual(len(plans), 3)
                if not enabled:
                    original = plans
                    continue
                for old, plan, cap in zip(original, plans, (10, 164, None), strict=True):
                    self.assertNotEqual(plan.id, old.id)
                    self.assertEqual(plan.settings.datasets[:-1], old.settings.datasets)
                    code = plan.settings.datasets[-1]
                    self.assertEqual((code.dataset_id, code.sample_limit), ("evalscope-humaneval", cap))
                    self.assertEqual(
                        code.dataset_revision,
                        next(
                            e.option.revision
                            for e in catalog("modelscope").values()
                            if e.option.benchmark == "humaneval"
                        ),
                    )

    @skipUnless(sandbox_available(), "Requires the WASI Python runtime")
    def test_code_fences_and_invalid_answers_never_use_native_match(self):
        case = Case(
            id="fixture-1",
            prompt="Implement add",
            expected="    return a+b",
            scorer="evalscope-humaneval",
            scoring_metadata=PROBLEM,
            primary_metric="accuracy",
        )
        with patch.object(scoring_adapter("humaneval"), "match_score", side_effect=AssertionError) as native:
            self.assertTrue(score(case, "```python\ndef add(a, b):\n    return a + b\n```"))
            self.assertTrue(score(case, "    return a + b"))
            for answer in ("    return a - b", "def invalid", "raise SystemExit(0)", ""):
                self.assertFalse(score(case, answer))
            native.assert_not_called()

    @skipUnless(sandbox_available(), "Requires the WASI Python runtime")
    def test_timeout_and_no_host_environment(self):
        with patch.dict("os.environ", {"MODELCALIPER_PRIVATE_TEST": "private"}):
            self.assertTrue(
                check_solution(
                    PROBLEM,
                    "    import os\n    assert 'MODELCALIPER_PRIVATE_TEST' not in os.environ\n    return a+b",
                )
            )
        with patch("model_caliper.humaneval._TIMEOUT", 0.5):
            self.assertFalse(check_solution(PROBLEM, "    while True: pass"))

    def test_missing_tests_are_a_scoring_error(self):
        with self.assertRaises(ValueError):
            check_solution({"entry_point": "add"}, "    return a+b")
