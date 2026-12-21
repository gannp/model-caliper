import os
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from time import monotonic, sleep
from unittest import TestCase, skipUnless
from unittest.mock import patch

from fastapi.testclient import TestClient

from model_caliper.api import create_app
from model_caliper.catalog import CatalogEntry, CatalogSource, catalog, catalog_requirement
from model_caliper.dataset_cache import DatasetCache
from model_caliper.datasets import DatasetOption
from model_caliper.evalscope_bridge import (
    EVALSCOPE_VERSION,
    evalscope_installed,
    load_benchmark,
    official_score,
)
from model_caliper.humaneval import sandbox_available


class CatalogTests(TestCase):
    def test_packaged_example_role_can_be_absent_but_content_must_be_text(self):
        metadata = {
            "category": "llm",
            "dataset_id": "example/text",
            "metrics": ["accuracy"],
            "aggregation": "mean",
        }
        statistics = {"total_samples": 30, "prompt_length": {"max": 1000}}
        self.assertIsNone(
            catalog_requirement(metadata, statistics, {"input": [{"id": "id", "content": "Hello"}]})
        )
        self.assertIsNotNone(
            catalog_requirement(metadata, statistics, {"input": [{"content": [{"type": "image"}]}]})
        )
        self.assertIsNotNone(catalog_requirement(metadata | {"requires_judge": True}, statistics, {}))

    @skipUnless(evalscope_installed(), "Requires the optional EvalScope runtime")
    def test_aime26_loads_numeric_modelscope_answers_including_zero(self):
        from datasets import Dataset as ArrowDataset
        from evalscope.api.dataset import RemoteDataLoader

        benchmark = next(
            entry.benchmark for entry in catalog().values() if entry.option.id == "evalscope-aime26"
        )
        self.assertIsNotNone(benchmark)
        rows = ArrowDataset.from_list(
            [
                {"problem": "Fixture one", "answer": 277, "solution": None},
                {"problem": "Fixture two", "answer": 0, "solution": 999},
                {"problem": "Fixture three", "answer": None, "solution": 7},
            ]
        )

        def read_fixture(loader, _hub, _session, _cache_dir):
            return loader._to_memory_dataset(rows)

        with (
            TemporaryDirectory() as directory,
            patch.dict(os.environ, {"MODELCALIPER_DATASET_CACHE_DIR": directory}),
            patch.object(
                RemoteDataLoader,
                "_load_cached_split",
                read_fixture,
            ),
        ):
            dataset = load_benchmark(benchmark)
        self.assertEqual([case.reference for case in dataset.cases], ["277", "0", "7"])
        self.assertTrue(official_score(dataset.cases[1], r"\boxed{0}"))
        self.assertFalse(official_score(dataset.cases[1], r"\boxed{999}"))

    @skipUnless(evalscope_installed(), "Requires the optional EvalScope runtime")
    def test_native_registry_distinguishes_direct_tasks_from_special_workflows(self):
        rows = {entry.option.benchmark: entry for entry in catalog().values()}
        for name in ("aime24", "ifeval", "anli", "gpqa_diamond"):
            with self.subTest(name=name):
                self.assertTrue(rows[name].option.runnable)
                self.assertIsNotNone(rows[name].benchmark)
        self.assertIn("指令遵循", rows["ifeval"].option.tags)
        self.assertEqual(rows["humaneval"].option.runnable, sandbox_available())
        for name in ("arena_hard", "a_okvqa"):
            with self.subTest(name=name):
                self.assertFalse(rows[name].option.runnable)
                self.assertIsNone(rows[name].benchmark)
                self.assertTrue(rows[name].option.unavailable_reason)

    @skipUnless(evalscope_installed(), "Requires the optional EvalScope runtime")
    def test_default_uses_modelscope_with_distinct_revisions(self):
        catalog.cache_clear()
        self.addCleanup(catalog.cache_clear)
        with patch.dict("os.environ", {"MODELCALIPER_DATASET_HUB": "modelscope"}):
            default = [entry for entry in catalog().values() if entry.benchmark]
        self.assertTrue(default)
        self.assertEqual({entry.option.source_hub for entry in default}, {"modelscope"})
        arc_default = next(entry for entry in default if entry.option.id == "evalscope-arc-easy")
        self.assertTrue(arc_default.option.revision.startswith(f"evalscope-{EVALSCOPE_VERSION}-ms-"))
        catalog.cache_clear()
        with patch.dict("os.environ", {"MODELCALIPER_DATASET_HUB": "huggingface"}):
            arc_hf = next(entry for entry in catalog().values() if entry.option.id == arc_default.option.id)
        self.assertEqual(arc_hf.option.source_hub, "huggingface")
        self.assertNotEqual(arc_hf.option.revision, arc_default.option.revision)

    @skipUnless(evalscope_installed(), "Requires the bundled EvalScope registry")
    def test_catalog_switch_dispatches_download_by_revision_and_preserves_other_cache(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            with (
                patch.dict(
                    os.environ,
                    {
                        "MODELCALIPER_DATASET_CACHE_DIR": str(root / "cache"),
                        "MODELCALIPER_DATASET_HUB": "modelscope",
                    },
                ),
                TestClient(create_app(root / "catalog.sqlite3")) as client,
            ):

                def rows(hub=None):
                    response = client.get("/api/v1/datasets", params={"hub": hub} if hub else None)
                    self.assertEqual(response.status_code, 200)
                    return {row["id"]: row for row in response.json()}

                ms_rows, hf_rows = rows(), rows("huggingface")
                ms_arc, hf_arc = ms_rows["evalscope-arc-easy"], hf_rows["evalscope-arc-easy"]
                self.assertEqual(ms_arc["source_hub"], "modelscope")
                self.assertEqual(hf_arc["source_hub"], "huggingface")
                self.assertEqual(ms_arc["alternate_revision"], hf_arc["revision"])
                self.assertEqual(hf_arc["alternate_revision"], ms_arc["revision"])
                self.assertEqual(ms_rows["starter-qa"], hf_rows["starter-qa"])
                self.assertFalse(hf_rows["evalscope-ai2d"]["downloadable"])
                self.assertEqual(client.get("/api/v1/datasets?hub=other").status_code, 422)
                self.assertFalse((root / "cache").exists())

                hf_only = next(
                    row
                    for row in hf_rows.values()
                    if row["managed"]
                    and not row["runnable"]
                    and row["downloadable"]
                    and ms_rows[row["id"]]["revision"] != row["revision"]
                )
                key = {"id": hf_only["id"], "revision": hf_only["revision"]}

                def snapshot(source, path):
                    self.assertEqual(source.hub, "huggingface")
                    self.assertIn(source.repository, hf_only["source"])
                    path.mkdir(parents=True)
                    fixture = path / "fixture.jsonl"
                    fixture.write_text('{"sample":"mock"}', encoding="utf-8")
                    return [fixture]

                with patch("model_caliper.dataset_cache.snapshot_files", side_effect=snapshot) as download:
                    self.assertEqual(client.post("/api/v1/datasets/download", json=key).status_code, 202)
                    limit = monotonic() + 5
                    status = rows("huggingface")[key["id"]]["download_status"]
                    while status == "downloading" and monotonic() < limit:
                        sleep(0.02)
                        status = rows("huggingface")[key["id"]]["download_status"]
                    self.assertEqual(status, "downloaded")
                    self.assertEqual(rows()[key["id"]]["download_status"], "not_downloaded")
                    download.assert_called_once()

                exported = client.get("/api/v1/datasets/official-task", params=key)
                self.assertEqual(exported.json()["dataset_hub"], "huggingface")
                self.assertEqual(client.delete("/api/v1/datasets/cache", params=key).status_code, 200)
                self.assertEqual(rows("huggingface")[key["id"]]["download_status"], "not_downloaded")

    @skipUnless(evalscope_installed(), "Requires the bundled EvalScope metadata")
    def test_catalog_details_use_versioned_metadata_without_downloading_questions(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            cache = root / "data-cache"
            with (
                patch.dict("os.environ", {"MODELCALIPER_DATASET_CACHE_DIR": str(cache)}),
                TestClient(create_app(root / "test.sqlite3")) as client,
            ):
                rows = {row["id"]: row for row in client.get("/api/v1/datasets").json()}
                aa_lcr = rows["evalscope-aa-lcr"]
                self.assertEqual(aa_lcr["overview"]["few_shot"], 0)
                self.assertEqual(aa_lcr["overview"]["primary_metric"], "accuracy")
                self.assertIn("LongContext", aa_lcr["overview"]["tags"])
                self.assertNotIn("description_zh", aa_lcr)
                self.assertIn("长上下文", aa_lcr["overview"]["summary_zh"])
                self.assertIn("long-context", aa_lcr["overview"]["summary_en"])
                for arc_summary in (
                    rows["evalscope-arc-easy"]["overview"][key] for key in ("summary_zh", "summary_en")
                ):
                    self.assertNotIn("\n", arc_summary)
                    self.assertLessEqual(len(arc_summary), 240)

                def details(row, revision=None):
                    return client.get(
                        "/api/v1/datasets/detail",
                        params={
                            "id": row["id"],
                            "revision": revision or row["revision"],
                        },
                    )

                detail = details(aa_lcr).json()
                self.assertIn("长上下文", detail["description_zh"])
                self.assertIn("long-context", detail["description_en"])
                self.assertNotIn("BEGIN INPUT DOCUMENTS", detail["description_en"])
                self.assertEqual(detail["evaluation_split"], "test")
                self.assertEqual(details(rows["evalscope-arc-easy"]).json()["subsets"][0]["name"], "ARC-Easy")
                self.assertEqual(details(aa_lcr, "different-version").status_code, 404)
                self.assertEqual(details(rows["starter-qa"]).status_code, 200)
                self.assertFalse(cache.exists())

    @skipUnless(evalscope_installed(), "Requires the bundled EvalScope registry")
    def test_every_official_entry_exports_an_upstream_task_configuration(self):
        from model_caliper.official_tasks import task_config_for

        entries = list(catalog().values())
        self.assertGreater(len(entries), 250)
        for entry in entries:
            with self.subTest(benchmark=entry.option.id):
                template = task_config_for(entry)
                self.assertEqual(template["datasets"], [entry.option.benchmark])
                self.assertNotIn("api_key", template)
                self.assertIn(template["dataset_hub"], {"modelscope", "huggingface"})
                if template["dataset_hub"] == "modelscope":
                    self.assertTrue(template["dataset_args"][entry.option.benchmark]["dataset_revision"])
        with (
            TemporaryDirectory() as directory,
            TestClient(create_app(Path(directory) / "catalog.sqlite3")) as client,
        ):
            option = next(entry.option for entry in entries if not entry.option.runnable)
            response = client.get(
                "/api/v1/datasets/official-task", params={"id": option.id, "revision": option.revision}
            )
            self.assertEqual(response.status_code, 200, response.text)
            self.assertEqual(response.json()["datasets"], [option.benchmark])

    @skipUnless(evalscope_installed(), "Requires the optional EvalScope runtime")
    def test_modelscope_split_resolution_keeps_subsets_and_fewshot_separate(self):
        from model_caliper.modelscope_loader import split_files

        with TemporaryDirectory() as work:
            root = Path(work)
            for subset in ("ARC-Easy", "ARC-Challenge"):
                folder = root / subset
                folder.mkdir()
                for name in ("test-00000-of-00001.parquet", "train-00000-of-00001.parquet"):
                    (folder / name).touch()
            self.assertEqual(
                split_files(root, "ARC-Easy", "test", False),
                [root / "ARC-Easy" / "test-00000-of-00001.parquet"],
            )
            self.assertEqual(split_files(root, "default", "test", False), [])
            standalone = root / "ifeval"
            standalone.mkdir()
            (standalone / "dataset_infos.json").touch()
            inputs = standalone / "ifeval_input_data.jsonl"
            inputs.touch()
            self.assertEqual(split_files(standalone, "default", "train", True), [inputs])
            self.assertEqual(split_files(standalone, "default", "train", False), [])

    @skipUnless(evalscope_installed(), "Requires the optional dataset download runtime")
    def test_manual_cache_is_lazy_persistent_and_distinct_from_execution_support(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            cache = root / "cache"
            item = DatasetOption(
                id="test-upstream",
                revision="v1",
                managed=True,
                runnable=False,
                unavailable_reason="Requires another inference engine",
                source_hub="modelscope",
            )
            entry = CatalogEntry(item, None, CatalogSource("modelscope", "example/test", "master"))
            key = item.id, item.revision
            ready_to_finish = Event()

            def fetch(source, path):
                self.assertEqual(source.repository, "example/test")
                if not ready_to_finish.wait(5):
                    raise TimeoutError("Test did not release the download")
                path.mkdir(parents=True)
                file = path / "test.jsonl"
                file.write_text('{"question":"an example"}', encoding="utf-8")
                (path / ".sdk-metadata").write_text("cache", encoding="utf-8")
                return [file]

            with (
                patch("model_caliper.api.catalog", return_value={key: entry}),
                patch(
                    "model_caliper.dataset_cache.snapshot_files",
                    side_effect=fetch,
                ) as fetch_files,
                patch.dict("os.environ", {"MODELCALIPER_DATASET_CACHE_DIR": str(cache)}),
            ):
                with TestClient(create_app(root / "test.sqlite3")) as client:

                    def option(session):
                        return next(
                            row for row in session.get("/api/v1/datasets").json() if row["id"] == item.id
                        )

                    self.assertEqual(option(client)["download_status"], "not_downloaded")
                    self.assertFalse(cache.exists())
                    fetch_files.assert_not_called()
                    status = client.post(
                        "/api/v1/datasets/download", json={"id": item.id, "revision": item.revision}
                    )
                    self.assertEqual(status.status_code, 202)
                    deleted = client.delete(
                        "/api/v1/datasets/cache", params={"id": item.id, "revision": item.revision}
                    )
                    self.assertEqual(deleted.status_code, 409)
                    ready_to_finish.set()
                    end = monotonic() + 5
                    while option(client)["download_status"] == "downloading" and monotonic() < end:
                        sleep(0.02)
                    saved = option(client)
                    self.assertEqual(
                        (saved["download_status"], saved["cache_kind"], saved["runnable"]),
                        ("downloaded", "snapshot", False),
                    )
                    self.assertTrue(saved["removable"])
                    self.assertEqual(client.get("/api/v1/tests").json(), [])
                with TestClient(create_app(root / "test.sqlite3")) as restarted:
                    self.assertEqual(option(restarted)["download_status"], "downloaded")
                    self.assertEqual(
                        restarted.post(
                            "/api/v1/datasets/download",
                            json={
                                "id": item.id,
                                "revision": item.revision,
                            },
                        ).status_code,
                        202,
                    )
                    fetch_files.assert_called_once()
                    source = next(cache.rglob("test.jsonl"))
                    expected = source.stat().st_size + (source.parent / ".sdk-metadata").stat().st_size
                    deleted = restarted.delete(
                        "/api/v1/datasets/cache", params={"id": item.id, "revision": item.revision}
                    )
                    self.assertEqual(deleted.json()["removed_bytes"], expected)
                    self.assertEqual(option(restarted)["download_status"], "not_downloaded")
                    self.assertFalse(source.parent.exists())
                    self.assertEqual(restarted.get("/api/v1/tests").json(), [])
                    self.assertEqual(
                        restarted.delete(
                            "/api/v1/datasets/cache",
                            params={
                                "id": "starter-qa",
                                "revision": "v1",
                            },
                        ).status_code,
                        404,
                    )

    @skipUnless(evalscope_installed(), "Requires the optional dataset cache runtime")
    def test_removal_keeps_prepared_splits_with_other_catalog_references(self):
        with TemporaryDirectory() as directory:
            cache = DatasetCache(Path(directory) / "cache")
            first = CatalogEntry(DatasetOption(id="arc", revision="v1"), None)
            second = CatalogEntry(DatasetOption(id="arc-easy", revision="v1"), None)
            shared = cache.root / "datasets" / ("arc-" + "0" * 32) / "data-00000-of-00001.arrow"
            private = cache.root / "datasets" / ("arc-" + "1" * 32) / "data-00000-of-00001.arrow"
            for file, content in ((shared, b"shared"), (private, b"private split")):
                file.parent.mkdir(parents=True)
                file.write_bytes(content)
            cache.receipt_path(cache.key(first.option)).parent.mkdir()
            cache._record(cache.key(first.option), "prepared", [shared, private])
            cache._record(cache.key(second.option), "prepared", [shared])

            removed = cache.remove(first)
            self.assertEqual(removed.removed_bytes, len(b"private split"))
            self.assertEqual(removed.shared_bytes, len(b"shared"))
            self.assertFalse(private.exists())
            self.assertEqual(cache.view(second).download_status, "downloaded")
            removed = cache.remove(second)
            self.assertEqual(removed.removed_bytes, len(b"shared"))
            self.assertFalse(shared.exists())

    def test_zero_bytes_freed_is_distinct_from_an_absent_cache_entry(self):
        with TemporaryDirectory() as directory:
            cache = DatasetCache(Path(directory) / "cache")
            shared = cache.root / "datasets" / ("split-" + "1" * 32) / "data.arrow"
            shared.parent.mkdir(parents=True)
            shared.write_bytes(b"shared")
            first, second = (
                CatalogEntry(DatasetOption(id=name, revision="v1"), None) for name in ("parent", "subset")
            )
            cache.receipt_path(cache.key(first.option)).parent.mkdir()
            for entry in (first, second):
                cache._record(cache.key(entry.option), "prepared", [shared])
            removed = cache.remove(first)
            self.assertFalse(removed.already_absent)
            self.assertEqual(removed.removed_bytes, 0)
            self.assertEqual(removed.shared_bytes, len(b"shared"))
            self.assertTrue(cache.remove(first).already_absent)
            self.assertEqual(cache.view(second).download_status, "downloaded")

    def test_bulk_removal_updates_usage_and_continues_past_busy_entries(self):
        from filelock import FileLock

        with TemporaryDirectory() as directory:
            root = Path(directory)
            cache = DatasetCache(root / "cache")
            entries = [
                CatalogEntry(DatasetOption(id=name, revision="v1", managed=True), None)
                for name in ("parent", "subset", "busy")
            ]
            keys = [cache.key(item.option) for item in entries]
            shared, private, busy, old = [
                cache.root / "datasets" / ("split-" + str(i) * 32) / "data.arrow" for i in range(4)
            ]
            for file, content in (
                (shared, b"shared"),
                (private, b"private split"),
                (busy, b"in use"),
                (old, b"old"),
            ):
                file.parent.mkdir(parents=True)
                file.write_bytes(content)
            alias = old.with_name("alias.arrow")
            os.link(old, alias)
            root.joinpath("outside.txt").write_bytes(b"unrelated")
            cache.receipt_path(keys[0]).parent.mkdir()
            for key, files in zip(keys, ([shared, private], [shared], [busy])):
                cache._record(key, "prepared", files)

            catalog_rows = {(item.option.id, item.option.revision): item for item in entries}
            selection = [
                {"id": name, "revision": "v1"}
                for name in ("parent", "busy", "subset", "parent", "starter-qa")
            ]
            with (
                patch("model_caliper.api.catalog", return_value=catalog_rows),
                patch.dict(
                    "os.environ",
                    {"MODELCALIPER_DATASET_CACHE_DIR": str(cache.root)},
                ),
                TestClient(create_app(root / "test.sqlite3")) as client,
            ):
                first_size = sum(path.stat().st_size for path in (shared, private, busy, old))
                self.assertEqual(client.get("/api/v1/datasets/cache").json()["used_bytes"], first_size)
                with FileLock(str(cache.receipt_path(keys[2]).with_suffix(".lock"))):
                    result = client.post("/api/v1/datasets/cache/remove", json={"datasets": selection})
                self.assertEqual(result.status_code, 200)
                payload = result.json()
                self.assertEqual([item["dataset"]["id"] for item in payload["removed"]], ["parent", "subset"])
                self.assertEqual(
                    sum(item["removed_bytes"] for item in payload["removed"]), len(b"private splitshared")
                )
                self.assertEqual(
                    [(item["id"], item["reason"]) for item in payload["skipped"]],
                    [("busy", "dataset_cache_busy"), ("starter-qa", "dataset_cache_not_found")],
                )
                self.assertEqual(client.get("/api/v1/datasets/cache").json()["used_bytes"], len(b"in useold"))
                self.assertTrue(busy.exists())
                self.assertTrue(old.exists())
                self.assertTrue(root.joinpath("outside.txt").exists())
                self.assertEqual(payload["already_absent"], [])
                retry = client.post("/api/v1/datasets/cache/remove", json={"datasets": selection}).json()
                self.assertEqual([row["dataset"]["id"] for row in retry["removed"]], ["busy"])
                self.assertEqual([row["id"] for row in retry["already_absent"]], ["parent", "subset"])
                self.assertEqual([row["id"] for row in retry["skipped"]], ["starter-qa"])
                again = client.delete("/api/v1/datasets/cache", params=selection[0]).json()
                self.assertTrue(again["already_absent"])
                self.assertEqual(again["removed_bytes"], 0)
