"""Run a trusted local task configuration with EvalScope's native evaluator."""

import argparse
import json
import os
from pathlib import Path
from typing import Any
from unittest.mock import patch
from uuid import UUID

from .catalog import CatalogEntry, catalog
from .evalscope_bridge import configure_official_adapter, dataset_cache_root, require_evalscope
from .store import Store


def task_config_for(entry: CatalogEntry) -> dict[str, Any]:
    name = entry.option.benchmark
    if not name:
        raise ValueError("This catalog entry has no registered upstream adapter.")
    source = entry.download_source
    hub = source.hub if source else entry.option.source_hub or "modelscope"
    options: dict[str, Any] = {}
    if hub == "modelscope":
        options["dataset_revision"] = (source.revision if source else None) or "master"
    elif source and source.revision:
        options["hf_dataset_revision"] = source.revision
    if entry.benchmark and entry.benchmark.subsets:
        options["subset_list"] = list(entry.benchmark.subsets)
    return {"datasets": [name], "dataset_hub": hub, "dataset_args": {name: options}}


def execute_official_task(values: dict[str, Any]) -> dict[str, Any]:
    require_evalscope()
    from evalscope.api import registry
    from evalscope.config import TaskConfig
    from evalscope.constants import EvalBackend
    from evalscope.run import run_task
    from evalscope.utils.resource_utils import load_benchmark_data

    task = TaskConfig.model_validate(values)
    if "humaneval" in task.datasets and not (task.sandbox and task.sandbox.enabled):
        raise ValueError("HumanEval native tasks require an enabled sandbox. The web workbench uses WASI.")
    if task.eval_backend != EvalBackend.NATIVE:
        return run_task(task)
    get_benchmark = registry.get_benchmark
    documents = load_benchmark_data()

    def resolve_adapter(name: str, config: TaskConfig | None = None):
        adapter = get_benchmark(name, config)
        if config is None:
            return adapter
        meta = (documents.get(name) or {}).get("meta") or {}
        return configure_official_adapter(adapter, text_dataset=meta.get("category") == "llm")

    # The CLI runs one task in its own process. Keep the upstream runner and only adapt dataset loading.
    with patch.object(registry, "get_benchmark", resolve_adapter):
        return run_task(task)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", type=Path, help="Local EvalScope TaskConfig JSON file")
    parser.add_argument("--deployment-id", type=UUID, help="Use a model already configured in ModelCaliper")
    parser.add_argument(
        "--database",
        type=Path,
        default=Path(
            os.environ.get(
                "MODELCALIPER_DB_PATH",
                ".modelcaliper/modelcaliper.sqlite3",
            )
        ),
    )
    args = parser.parse_args()
    values = json.loads(args.task.read_text(encoding="utf-8"))
    if not isinstance(values, dict):
        parser.error("The task configuration must be a JSON object.")
    official_names = {entry.option.benchmark for entry in catalog().values()}
    if (
        not isinstance(values.get("datasets"), list)
        or not values["datasets"]
        or any(not isinstance(name, str) or name not in official_names for name in values["datasets"])
    ):
        parser.error("Select benchmark names from the installed EvalScope catalog.")
    if args.deployment_id is not None:
        if not args.database.is_file():
            parser.error("The ModelCaliper database was not found. Use --database to select it.")
        store = Store(args.database)
        model = store.deployment(args.deployment_id)
        if model is None:
            parser.error("The saved model configuration was not found.")
        values.update(
            model=model.served_model_id,
            api_url=str(model.endpoint).rstrip("/").removesuffix("/chat/completions"),
            api_key=store.api_key_for(model) or "EMPTY",
        )
        values.setdefault("eval_type", "openai_api")
    values.setdefault("dataset_dir", str(dataset_cache_root()))
    values.setdefault("work_dir", ".modelcaliper/official-runs")
    reports = execute_official_task(values)
    print(
        json.dumps(
            {
                name: report.model_dump(mode="json") if hasattr(report, "model_dump") else report
                for name, report in reports.items()
            }
        )
    )


if __name__ == "__main__":
    main()
