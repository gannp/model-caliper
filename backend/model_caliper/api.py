import os
import sqlite3
from asyncio import to_thread
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated, Literal
from uuid import UUID

from fastapi import FastAPI, HTTPException, Query, Request, Response, status
from fastapi.exception_handlers import request_validation_exception_handler
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import Field

from .builtin_plans import BUILT_IN_IDS, built_in_plans
from .catalog import DatasetHub, alternate_dataset_hub, catalog, default_dataset_hub
from .credentials import CredentialError
from .dataset_cache import CacheBusy, DatasetCache
from .datasets import (
    BenchmarkDetail,
    Dataset,
    DatasetCacheBatchInput,
    DatasetCacheBatchRemoval,
    DatasetCacheRemoval,
    DatasetCacheSkip,
    DatasetCacheUsage,
    DatasetInput,
    DatasetKey,
    DatasetOption,
    DatasetRef,
)
from .independent_reports import (
    TestComparison,
    TestReport,
    build_test_report,
    compare_tests,
    comparison_html,
    test_csv,
    test_html,
)
from .models import Contract, Deployment, DeploymentWrite, Experiment, ExperimentInput, make_experiment
from .official_tasks import task_config_for
from .reports import EvaluationReport, build_report, csv_for_cases, html_report
from .results import Run, RunInput
from .runner import RunBusy, Runner
from .store import Store
from .test_config import QualityTest, SavedTestPlan, TestInput, TestKind, TestPlanInput


class PilotInput(Contract):
    deployment_id: UUID
    max_output_tokens: int = Field(ge=1, le=131072)
    thinking_mode: Literal["default", "on", "off"] = "default"
    selection: Literal["sample", "capped"] = "sample"


def create_app(database_path: Path | None = None) -> FastAPI:
    path = database_path or Path(
        os.environ.get(
            "MODELCALIPER_DB_PATH",
            ".modelcaliper/modelcaliper.sqlite3",
        )
    )
    store = Store(path)
    cache = DatasetCache()
    runner = Runner(store, cache)

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        store.initialize()
        try:
            yield
        finally:
            await runner.shutdown()
            await cache.shutdown()

    app = FastAPI(title="ModelCaliper", version="0.3.0", lifespan=lifespan)

    @app.exception_handler(RequestValidationError)
    async def validation_error(request: Request, exc: RequestValidationError) -> Response:
        if request.method in {"POST", "PUT"} and request.url.path.startswith("/api/v1/deployments"):
            # Pydantic's input and context can contain the API key from a rejected request.
            detail = [{field: error[field] for field in ("loc", "msg", "type")} for error in exc.errors()]
            return JSONResponse(status_code=422, content={"detail": detail})
        return await request_validation_exception_handler(request, exc)

    @app.get("/api/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/api/v1/deployments")
    def deployments() -> list[Deployment]:
        return store.deployments()

    def save_deployment(payload: DeploymentWrite, deployment_id: UUID | None = None) -> Deployment:
        try:
            deployment = store.save_deployment(payload, deployment_id)
        except CredentialError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        if deployment is None:
            raise HTTPException(status_code=404, detail="Deployment was not found.")
        return deployment

    @app.post("/api/v1/deployments", status_code=status.HTTP_201_CREATED)
    def register_deployment(payload: DeploymentWrite) -> Deployment:
        return save_deployment(payload)

    @app.put("/api/v1/deployments/{deployment_id}")
    def update_deployment(deployment_id: UUID, payload: DeploymentWrite) -> Deployment:
        return save_deployment(payload, deployment_id)

    @app.delete("/api/v1/deployments/{deployment_id}", status_code=status.HTTP_204_NO_CONTENT)
    def remove_deployment(deployment_id: UUID) -> Response:
        store.delete_deployment(deployment_id)
        return Response(status_code=status.HTTP_204_NO_CONTENT)

    def catalog_revisions():
        hub = default_dataset_hub()
        return catalog(alternate_dataset_hub(hub)) | catalog(hub)

    @app.get("/api/v1/datasets")
    def datasets(hub: DatasetHub | None = None) -> list[DatasetOption]:
        hub = hub or default_dataset_hub()
        official = catalog(hub)
        alternate = {
            entry.option.id: entry.option.revision
            for entry in catalog(alternate_dataset_hub(hub)).values()
            if entry.benchmark is not None
        }
        official_ids = {entry.option.id for entry in official.values()}
        local = [
            DatasetOption(**DatasetRef.from_dataset(dataset).model_dump(exclude={"upstream_revision"}))
            for dataset in store.datasets()
            if dataset.id not in official_ids
        ]
        return local + [
            cache.view(entry).model_copy(update={"alternate_revision": alternate.get(entry.option.id)})
            if entry.benchmark is not None
            else cache.view(entry)
            for entry in official.values()
        ]

    @app.get("/api/v1/datasets/detail")
    def dataset_detail(key: Annotated[DatasetKey, Query()]) -> BenchmarkDetail:
        entry = catalog_revisions().get((key.id, key.revision))
        if entry is not None:
            return entry.detail or BenchmarkDetail()
        if store.dataset(key.id, key.revision) is not None:
            return BenchmarkDetail()
        raise HTTPException(status_code=404, detail="找不到该题库版本。")

    @app.get("/api/v1/datasets/official-task")
    def official_dataset_task(key: Annotated[DatasetKey, Query()]) -> JSONResponse:
        entry = catalog_revisions().get((key.id, key.revision))
        if entry is None or not entry.option.benchmark:
            raise HTTPException(status_code=404, detail="找不到该官方题库版本。")
        return JSONResponse(
            task_config_for(entry),
            headers={
                "Content-Disposition": f'attachment; filename="{entry.option.benchmark}-task.json"',
            },
        )

    @app.post("/api/v1/datasets/download", status_code=status.HTTP_202_ACCEPTED)
    async def download_dataset(payload: DatasetKey) -> DatasetOption:
        entry = (await to_thread(catalog_revisions)).get((payload.id, payload.revision))
        if entry is None:
            raise HTTPException(status_code=404, detail="找不到该官方题库版本。")
        try:
            return cache.start(entry)
        except CacheBusy as exc:
            raise HTTPException(status_code=409, detail="dataset_cache_busy") from exc
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @app.get("/api/v1/datasets/cache")
    def dataset_cache_usage() -> DatasetCacheUsage:
        return DatasetCacheUsage(used_bytes=cache.usage_bytes())

    def remove_cache(key: DatasetKey) -> DatasetCacheRemoval:
        entry = catalog_revisions().get((key.id, key.revision))
        if entry is None:
            raise HTTPException(status_code=404, detail="dataset_cache_not_found")
        active = store.active_run()
        settings = active.test.settings if active and active.test else None
        if isinstance(settings, QualityTest) and any(
            selection.key == (key.id, key.revision) for selection in settings.dataset_selections()
        ):
            raise HTTPException(status_code=409, detail="dataset_cache_busy")
        try:
            return cache.remove(entry)
        except CacheBusy as exc:
            raise HTTPException(status_code=409, detail="dataset_cache_busy") from exc
        except OSError as exc:
            raise HTTPException(status_code=500, detail="dataset_cache_remove_failed") from exc

    @app.delete("/api/v1/datasets/cache")
    def remove_dataset_cache(key: Annotated[DatasetKey, Query()]) -> DatasetCacheRemoval:
        return remove_cache(key)

    @app.post("/api/v1/datasets/cache/remove")
    def remove_dataset_caches(payload: DatasetCacheBatchInput) -> DatasetCacheBatchRemoval:
        removed, already_absent, skipped = [], [], []
        seen = set()
        for key in payload.datasets:
            identity = key.id, key.revision
            if identity in seen:
                continue
            seen.add(identity)
            try:
                result = remove_cache(key)
                if result.already_absent:
                    already_absent.append(result.dataset)
                else:
                    removed.append(result)
            except HTTPException as exc:
                skipped.append(DatasetCacheSkip(id=key.id, revision=key.revision, reason=exc.detail))
        return DatasetCacheBatchRemoval(removed=removed, already_absent=already_absent, skipped=skipped)

    @app.post("/api/v1/datasets", status_code=status.HTTP_201_CREATED)
    def register_dataset(payload: DatasetInput) -> DatasetRef:
        if payload.id in {entry.option.id for entry in catalog_revisions().values()}:
            raise HTTPException(
                status_code=409, detail="This official dataset is loaded automatically when selected."
            )
        if any(case.scorer not in ("exact", "json") for case in payload.cases):
            raise HTTPException(
                status_code=422, detail="Imported datasets support the exact and json scoring rules."
            )
        dataset = Dataset.freeze(payload)
        try:
            store.add_dataset(dataset)
        except sqlite3.IntegrityError as exc:
            raise HTTPException(status_code=409, detail="This dataset revision already exists.") from exc
        return DatasetRef.from_dataset(dataset)

    @app.get("/api/v1/experiments")
    def experiments() -> list[Experiment]:
        return store.experiments()

    @app.post("/api/v1/experiments", status_code=status.HTTP_201_CREATED)
    def plan_experiment(payload: ExperimentInput) -> Experiment:
        baseline = store.deployment(payload.baseline_id)
        if baseline is None:
            raise HTTPException(status_code=404, detail="Baseline deployment was not found.")
        candidate = store.deployment(payload.candidate_id)
        if candidate is None:
            raise HTTPException(status_code=404, detail="Candidate deployment was not found.")
        experiment = make_experiment(payload, baseline, candidate)
        store.add_experiment(experiment)
        return experiment

    @app.get("/api/v1/experiments/{experiment_id}")
    def experiment_detail(experiment_id: UUID) -> Experiment:
        experiment = store.experiment(experiment_id)
        if experiment is None:
            raise HTTPException(status_code=404, detail="Experiment was not found.")
        return experiment

    @app.get("/api/v1/experiments/{experiment_id}/runs")
    def experiment_runs(experiment_id: UUID) -> list[Run]:
        experiment_detail(experiment_id)
        return store.runs(experiment_id)

    @app.post("/api/v1/experiments/{experiment_id}/runs", status_code=status.HTTP_202_ACCEPTED)
    async def start_run(experiment_id: UUID, options: RunInput) -> Run:
        experiment = experiment_detail(experiment_id)
        if any(store.deployment(model.id) is None for model in (experiment.baseline, experiment.candidate)):
            raise HTTPException(
                status_code=422, detail="A model configuration used by this plan was deleted."
            )
        dataset = store.dataset(experiment.dataset_id, experiment.dataset_revision)
        if dataset is None:
            raise HTTPException(status_code=422, detail="Import the planned dataset revision before running.")
        try:
            return runner.start(experiment, dataset, options)
        except RunBusy as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @app.get("/api/v1/runs/{run_id}")
    def run_detail(run_id: UUID) -> Run:
        run = store.run(run_id)
        if run is None:
            raise HTTPException(status_code=404, detail="Run was not found.")
        return runner.progress(run)

    @app.get("/api/v1/runs/{run_id}/report")
    def report(run_id: UUID) -> EvaluationReport:
        run = run_detail(run_id)
        if run.status == "running":
            raise HTTPException(status_code=409, detail="The report is ready when the run finishes.")
        if run.experiment_id is None or run.dataset is None:
            raise HTTPException(status_code=404, detail="This run is an independent test.")
        experiment = experiment_detail(run.experiment_id)
        dataset = store.dataset(run.dataset.id, run.dataset.revision)
        if dataset is None or dataset.sha256 != run.dataset.sha256:
            raise HTTPException(status_code=409, detail="The frozen dataset cannot be verified.")
        evidence, groups = store.run_evidence(run_id)
        return build_report(run, experiment, dataset, evidence, groups)

    @app.get("/api/v1/runs/{run_id}/export")
    def export(run_id: UUID, format: Literal["html", "csv", "json"] = "html") -> Response:
        result = report(run_id)
        if format == "csv":
            output, media_type = csv_for_cases(result), "text/csv"
        elif format == "json":
            output, media_type = result.model_dump_json(indent=2), "application/json"
        else:
            output, media_type = html_report(result), "text/html"
        return Response(
            output,
            media_type=media_type,
            headers={
                "Content-Disposition": f'attachment; filename="modelcaliper-{run_id}.{format}"',
                "X-Content-Type-Options": "nosniff",
            },
        )

    @app.get("/api/v1/test-plans")
    def test_plans(kind: TestKind, hub: DatasetHub | None = None) -> list[SavedTestPlan]:
        return built_in_plans(kind, hub or default_dataset_hub()) + store.test_plans(kind)

    @app.post("/api/v1/test-plans", status_code=status.HTTP_201_CREATED)
    def save_test_plan(settings: TestPlanInput) -> SavedTestPlan:
        plan = SavedTestPlan(settings=settings)
        store.add_test_plan(plan)
        return plan

    @app.delete("/api/v1/test-plans/{plan_id}", status_code=status.HTTP_204_NO_CONTENT)
    def delete_test_plan(plan_id: UUID) -> None:
        if plan_id in BUILT_IN_IDS:
            raise HTTPException(status_code=403, detail="built_in_plan_read_only")
        store.delete_test_plan(plan_id)

    @app.get("/api/v1/tests")
    def tests() -> list[Run]:
        return [runner.progress(run) for run in store.runs(None)]

    @app.post("/api/v1/tests", status_code=status.HTTP_202_ACCEPTED)
    async def start_test(settings: TestInput) -> Run:
        deployment = store.deployment(settings.deployment_id)
        if deployment is None:
            raise HTTPException(status_code=404, detail="Deployment was not found.")
        sources = []
        if isinstance(settings, QualityTest):
            entries = await to_thread(catalog_revisions)
            for selection in settings.dataset_selections():
                entry = entries.get(selection.key)
                if entry is not None and not entry.option.runnable:
                    raise HTTPException(status_code=422, detail=entry.option.unavailable_reason)
                benchmark = entry.benchmark if entry else None
                dataset = store.dataset(*selection.key) if benchmark is None else None
                source = benchmark or dataset
                if source is None:
                    raise HTTPException(
                        status_code=422, detail="Unavailable dataset revision: " + " / ".join(selection.key)
                    )
                available = (
                    {subset.name for subset in entry.detail.subsets}
                    if entry and entry.detail and benchmark
                    else ({case.subset_name for case in dataset.cases} if dataset is not None else set())
                )
                unknown = set(selection.subsets) - available
                if unknown:
                    raise HTTPException(
                        status_code=422,
                        detail=f"Unknown subsets for {selection.dataset_id}: " + ", ".join(sorted(unknown)),
                    )
                sources.append(source)
        try:
            return runner.start_test(settings, deployment, tuple(sources))
        except RunBusy as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @app.post("/api/v1/deployments/{deployment_id}/thinking-check", status_code=202)
    async def check_thinking(deployment_id: UUID) -> Run:
        deployment = store.deployment(deployment_id)
        if not deployment:
            raise HTTPException(status_code=404, detail="Model unavailable.")
        try:
            return runner.start_control(deployment)
        except RunBusy as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @app.post("/api/v1/tests/{run_id}/rescore", status_code=202)
    async def rescore(run_id: UUID) -> Run:
        try:
            return runner.repeat_frozen(run_detail(run_id))
        except RunBusy as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @app.post("/api/v1/tests/{run_id}/pilot", status_code=202)
    async def pilot(run_id: UUID, options: PilotInput) -> Run:
        origin = run_detail(run_id)
        deployment = store.deployment(options.deployment_id)
        if not deployment or not origin.test or deployment.id != origin.test.deployment.id:
            raise HTTPException(status_code=422, detail="Use the original model configuration.")
        if (deployment.served_model_id, deployment.endpoint) != (
            origin.test.deployment.served_model_id,
            origin.test.deployment.endpoint,
        ):
            raise HTTPException(status_code=422, detail="Model or endpoint changed since this evaluation.")
        try:
            return runner.repeat_frozen(
                origin,
                deployment=deployment,
                tokens=options.max_output_tokens,
                thinking_mode=options.thinking_mode,
                selection=options.selection,
            )
        except RunBusy as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @app.get("/api/v1/tests/{run_id}/report")
    def test_report(run_id: UUID) -> TestReport:
        run = run_detail(run_id)
        if run.test is None:
            raise HTTPException(status_code=404, detail="This run is a legacy comparison.")
        if run.status == "running":
            raise HTTPException(status_code=409, detail="The report is ready when the test finishes.")
        samples = store.run_samples(run_id)
        if samples is None and run.dataset is not None:
            # Pre-upgrade reports still read the original imported versions.
            dataset = store.dataset(run.dataset.id, run.dataset.revision)
            if dataset is None or dataset.sha256 != run.dataset.sha256:
                raise HTTPException(status_code=409, detail="The frozen dataset cannot be verified.")
            settings = run.test.settings
            if isinstance(settings, QualityTest):
                (selection,) = settings.dataset_selections()
                samples = settings.take_samples(settings.dataset_samples(selection, dataset.cases))
        evidence, groups = store.run_evidence(run_id)
        return build_test_report(run, samples or [], evidence, groups)

    @app.get("/api/v1/tests/compare")
    def compare(left: UUID, right: UUID) -> TestComparison:
        try:
            return compare_tests(test_report(left), test_report(right))
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @app.get("/api/v1/tests/compare/export")
    def export_comparison(left: UUID, right: UUID, format: Literal["html", "json"] = "html") -> Response:
        result = compare(left, right)
        if format == "json":
            output, media_type = result.model_dump_json(indent=2), "application/json"
        else:
            output, media_type = comparison_html(result), "text/html"
        return Response(
            output,
            media_type=media_type,
            headers={
                "Content-Disposition": f'attachment; filename="modelcaliper-comparison-{left}-{right}.{format}"',
                "X-Content-Type-Options": "nosniff",
            },
        )

    @app.get("/api/v1/tests/{run_id}/export")
    def export_test(run_id: UUID, format: Literal["html", "csv", "json"] = "html") -> Response:
        result = test_report(run_id)
        if format == "csv":
            output, media_type = test_csv(result), "text/csv"
        elif format == "json":
            output, media_type = result.model_dump_json(indent=2), "application/json"
        else:
            output, media_type = test_html(result), "text/html"
        return Response(
            output,
            media_type=media_type,
            headers={
                "Content-Disposition": f'attachment; filename="modelcaliper-test-{run_id}.{format}"',
                "X-Content-Type-Options": "nosniff",
            },
        )

    if frontend_dir := os.environ.get("MODELCALIPER_WEB_DIR"):
        web_root = Path(frontend_dir).resolve()
        entry = web_root / "index.html"
        if not entry.is_file():
            raise ValueError("MODELCALIPER_WEB_DIR must point to a built frontend containing index.html.")

        # Only the HTML entry has a stable URL across builds. Vite versions the assets.
        @app.api_route("/", methods=["GET", "HEAD"], include_in_schema=False)
        @app.api_route("/index.html", methods=["GET", "HEAD"], include_in_schema=False)
        async def web_entry() -> FileResponse:
            return FileResponse(entry, headers={"Cache-Control": "no-store"})

        app.mount("/", StaticFiles(directory=web_root, html=True), name="web")

    return app
