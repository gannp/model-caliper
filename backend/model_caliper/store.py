import os
import sqlite3
from contextlib import closing, contextmanager
from datetime import UTC, datetime
from pathlib import Path
from time import time
from typing import Iterator
from uuid import UUID

from pydantic import TypeAdapter

from .credentials import CredentialError, CredentialVault
from .datasets import STARTER, Case, Dataset
from .models import Deployment, DeploymentWrite, Experiment
from .results import Evidence, Performance, Run
from .test_config import SavedTestPlan, TestKind

LEASE_SECONDS = 35
CASE_LIST = TypeAdapter(list[Case])
DEPLOYMENT_QUERY = """
    SELECT d.snapshot, c.deployment_id IS NOT NULL FROM deployments d
    LEFT JOIN deployment_credentials c ON c.deployment_id = d.id
"""


class Store:
    def __init__(self, database_path: Path):
        self.database_path = database_path
        self.credentials = CredentialVault(database_path)

    @contextmanager
    def connection(self) -> Iterator[sqlite3.Connection]:
        with closing(sqlite3.connect(self.database_path, timeout=5)) as connection, connection:
            yield connection

    def initialize(self) -> None:
        self.database_path.parent.mkdir(parents=True, exist_ok=True)
        with self.connection() as connection:
            connection.executescript("""
                CREATE TABLE IF NOT EXISTS deployments (
                    id TEXT PRIMARY KEY,
                    snapshot TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS deployment_credentials (
                    deployment_id TEXT PRIMARY KEY REFERENCES deployments(id),
                    ciphertext BLOB NOT NULL
                );
                CREATE TABLE IF NOT EXISTS experiments (
                    id TEXT PRIMARY KEY,
                    snapshot TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS datasets (
                    name TEXT NOT NULL,
                    revision TEXT NOT NULL,
                    snapshot TEXT NOT NULL,
                    PRIMARY KEY(name, revision)
                );
                CREATE TABLE IF NOT EXISTS runs (
                    id TEXT PRIMARY KEY,
                    experiment_id TEXT NOT NULL,
                    active INTEGER NOT NULL,
                    lease_until REAL NOT NULL,
                    snapshot TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS test_plans (
                    id TEXT PRIMARY KEY,
                    kind TEXT NOT NULL,
                    snapshot TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS evidence (
                    run_id TEXT NOT NULL,
                    sequence INTEGER NOT NULL,
                    snapshot TEXT NOT NULL,
                    PRIMARY KEY(run_id, sequence)
                );
                CREATE TABLE IF NOT EXISTS metrics (
                    run_id TEXT NOT NULL,
                    snapshot TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS run_samples (
                    run_id TEXT PRIMARY KEY,
                    snapshot BLOB NOT NULL
                );
            """)
            connection.execute(
                "INSERT OR IGNORE INTO datasets (name, revision, snapshot) VALUES (?, ?, ?)",
                (STARTER.id, STARTER.revision, STARTER.model_dump_json()),
            )

    @staticmethod
    def _decode_deployment(snapshot: str, has_api_key: int) -> Deployment:
        return Deployment.model_validate_json(snapshot).model_copy(update={"has_api_key": bool(has_api_key)})

    def deployment(self, deployment_id: UUID) -> Deployment | None:
        with self.connection() as connection:
            row = connection.execute(
                DEPLOYMENT_QUERY + " WHERE d.id = ?",
                (str(deployment_id),),
            ).fetchone()
        return self._decode_deployment(*row) if row else None

    def save_deployment(
        self, payload: DeploymentWrite, deployment_id: UUID | None = None
    ) -> Deployment | None:
        with self.connection() as connection:
            connection.execute("BEGIN IMMEDIATE")
            current = None
            if deployment_id is not None:
                row = connection.execute(
                    DEPLOYMENT_QUERY + " WHERE d.id = ?", (str(deployment_id),)
                ).fetchone()
                if row is None:
                    return None
                current = self._decode_deployment(*row)

            key_supplied = "api_key" in payload.model_fields_set
            replace_key = key_supplied or payload.api_key_env is not None
            legacy_env = payload.api_key_env
            if current is not None and not key_supplied and "api_key_env" not in payload.model_fields_set:
                legacy_env = current.api_key_env
            retained_key = current is not None and current.has_api_key and not replace_key
            if (
                current is not None
                and current.api_origin != payload.api_origin
                and (retained_key or (legacy_env and "api_key_env" not in payload.model_fields_set))
            ):
                raise CredentialError("For a different API origin, enter an API key or clear the saved key.")

            data = payload.model_dump(exclude={"api_key_env"})
            if current is not None:
                data.update(id=current.id, created_at=current.created_at)
            secret = payload.api_key.get_secret_value() if payload.api_key is not None else None
            deployment = Deployment(
                **data, api_key_env=legacy_env, has_api_key=secret is not None or retained_key
            )
            identifier = str(deployment.id)
            connection.execute(
                "INSERT INTO deployments (id, snapshot) VALUES (?, ?) "
                "ON CONFLICT(id) DO UPDATE SET snapshot = excluded.snapshot",
                (identifier, deployment.model_dump_json(exclude={"has_api_key"})),
            )
            if secret is not None:
                first = connection.execute("SELECT 1 FROM deployment_credentials LIMIT 1").fetchone() is None
                ciphertext = self.credentials.encrypt(secret, create=first)
                connection.execute(
                    "INSERT INTO deployment_credentials (deployment_id, ciphertext) VALUES (?, ?) "
                    "ON CONFLICT(deployment_id) DO UPDATE SET ciphertext = excluded.ciphertext",
                    (identifier, ciphertext),
                )
            elif replace_key:
                connection.execute(
                    "DELETE FROM deployment_credentials WHERE deployment_id = ?", (identifier,)
                )
            return deployment

    def deployment_api_key(self, deployment: Deployment) -> str:
        with self.connection() as connection:
            row = connection.execute(
                """
                SELECT c.ciphertext, d.snapshot FROM deployment_credentials c
                JOIN deployments d ON d.id = c.deployment_id WHERE d.id = ?
            """,
                (str(deployment.id),),
            ).fetchone()
        if row is None or Deployment.model_validate_json(row[1]).api_origin != deployment.api_origin:
            raise CredentialError(
                "The saved API key is unavailable for this API address. Review the model configuration."
            )
        return self.credentials.decrypt(row[0])

    def api_key_for(self, deployment: Deployment) -> str | None:
        if deployment.has_api_key:
            return self.deployment_api_key(deployment)
        if deployment.api_key_env:
            key = os.environ.get(deployment.api_key_env)
            if not key or any(ord(char) < 32 or ord(char) > 126 for char in key):
                raise CredentialError(
                    f"Credential environment variable {deployment.api_key_env} is missing or invalid."
                )
            return key
        return None

    def deployments(self) -> list[Deployment]:
        with self.connection() as connection:
            rows = connection.execute(DEPLOYMENT_QUERY + " ORDER BY d.rowid DESC").fetchall()
        return [self._decode_deployment(*row) for row in rows]

    def delete_deployment(self, deployment_id: UUID) -> None:
        with self.connection() as connection:
            identifier = str(deployment_id)
            connection.execute("DELETE FROM deployment_credentials WHERE deployment_id = ?", (identifier,))
            connection.execute("DELETE FROM deployments WHERE id = ?", (identifier,))

    def add_experiment(self, experiment: Experiment) -> None:
        with self.connection() as connection:
            connection.execute(
                "INSERT INTO experiments (id, snapshot) VALUES (?, ?)",
                (str(experiment.id), experiment.model_dump_json()),
            )

    def experiment(self, experiment_id: UUID) -> Experiment | None:
        with self.connection() as connection:
            row = connection.execute(
                "SELECT snapshot FROM experiments WHERE id = ?",
                (str(experiment_id),),
            ).fetchone()
        return Experiment.model_validate_json(row[0]) if row else None

    def experiments(self) -> list[Experiment]:
        with self.connection() as connection:
            rows = connection.execute("SELECT snapshot FROM experiments ORDER BY rowid DESC").fetchall()
        return [Experiment.model_validate_json(row[0]) for row in rows]

    def datasets(self) -> list[Dataset]:
        with self.connection() as connection:
            rows = connection.execute("SELECT snapshot FROM datasets ORDER BY rowid").fetchall()
        return [Dataset.model_validate_json(row[0]) for row in rows]

    def dataset(self, name: str, revision: str) -> Dataset | None:
        with self.connection() as connection:
            row = connection.execute(
                "SELECT snapshot FROM datasets WHERE name = ? AND revision = ?",
                (name, revision),
            ).fetchone()
        return Dataset.model_validate_json(row[0]) if row else None

    def add_dataset(self, dataset: Dataset) -> None:
        with self.connection() as connection:
            connection.execute(
                "INSERT INTO datasets (name, revision, snapshot) VALUES (?, ?, ?)",
                (dataset.id, dataset.revision, dataset.model_dump_json()),
            )

    def add_test_plan(self, plan: SavedTestPlan) -> None:
        with self.connection() as connection:
            connection.execute(
                "INSERT INTO test_plans (id, kind, snapshot) VALUES (?, ?, ?)",
                (str(plan.id), plan.settings.kind, plan.model_dump_json()),
            )

    def test_plans(self, kind: TestKind) -> list[SavedTestPlan]:
        with self.connection() as connection:
            rows = connection.execute(
                "SELECT snapshot FROM test_plans WHERE kind = ? ORDER BY rowid DESC",
                (kind,),
            ).fetchall()
        return [SavedTestPlan.model_validate_json(row[0]) for row in rows]

    def delete_test_plan(self, plan_id: UUID) -> None:
        with self.connection() as connection:
            connection.execute("DELETE FROM test_plans WHERE id = ?", (str(plan_id),))

    @staticmethod
    def _expire_runs(connection: sqlite3.Connection, now: float) -> None:
        for run_id, snapshot in connection.execute(
            "SELECT id, snapshot FROM runs WHERE active = 1 AND lease_until <= ?",
            (now,),
        ):
            run = Run.model_validate_json(snapshot)
            run.status = "interrupted"
            run.in_flight = 0
            run.phase = "finished"
            run.error = "The execution worker stopped responding."
            run.finished_at = datetime.now(UTC)
            connection.execute(
                "UPDATE runs SET active = 0, snapshot = ? WHERE id = ?",
                (run.model_dump_json(), run_id),
            )

    def start_run(self, run: Run) -> bool:
        with self.connection() as connection:
            connection.execute("BEGIN IMMEDIATE")
            now = time()
            self._expire_runs(connection, now)
            active = connection.execute("SELECT 1 FROM runs WHERE active = 1").fetchone()
            if active:
                return False
            connection.execute(
                "INSERT INTO runs (id, experiment_id, active, lease_until, snapshot) VALUES (?, ?, 1, ?, ?)",
                (
                    str(run.id),
                    str(run.experiment_id) if run.experiment_id else "",
                    now + LEASE_SECONDS,
                    run.model_dump_json(),
                ),
            )
            return True

    def heartbeat(self, run_id: UUID) -> bool:
        now = time()
        with self.connection() as connection:
            updated = connection.execute(
                "UPDATE runs SET lease_until = ? WHERE id = ? AND active = 1 AND lease_until > ?",
                (now + LEASE_SECONDS, str(run_id), now),
            )
        return updated.rowcount == 1

    def active_run(self) -> Run | None:
        with self.connection() as connection:
            row = connection.execute(
                "SELECT snapshot FROM runs WHERE active = 1 AND lease_until > ?",
                (time(),),
            ).fetchone()
        return Run.model_validate_json(row[0]) if row else None

    def runs(self, experiment_id: UUID | None) -> list[Run]:
        with self.connection() as connection:
            connection.execute("BEGIN IMMEDIATE")
            self._expire_runs(connection, time())
            rows = connection.execute(
                "SELECT snapshot FROM runs WHERE experiment_id = ? ORDER BY rowid DESC",
                (str(experiment_id) if experiment_id else "",),
            ).fetchall()
        return [Run.model_validate_json(row[0]) for row in rows]

    def run(self, run_id: UUID) -> Run | None:
        with self.connection() as connection:
            connection.execute("BEGIN IMMEDIATE")
            self._expire_runs(connection, time())
            row = connection.execute("SELECT snapshot FROM runs WHERE id = ?", (str(run_id),)).fetchone()
        return Run.model_validate_json(row[0]) if row else None

    def record(
        self,
        run: Run,
        evidence: list[Evidence],
        group: Performance | None = None,
        *,
        samples: list[Case] | None = None,
    ) -> bool:
        # Advancing progress and writing its evidence are one transaction.
        with self.connection() as connection:
            updated = connection.execute(
                "UPDATE runs SET snapshot = ? WHERE id = ? AND active = 1 AND lease_until > ?",
                (run.model_dump_json(), str(run.id), time()),
            )
            if updated.rowcount != 1:
                return False
            connection.executemany(
                "INSERT INTO evidence (run_id, sequence, snapshot) VALUES (?, ?, ?)",
                ((str(run.id), row.sequence, row.model_dump_json()) for row in evidence),
            )
            if group is not None:
                connection.execute(
                    "INSERT INTO metrics (run_id, snapshot) VALUES (?, ?)",
                    (str(run.id), group.model_dump_json()),
                )
            if samples is not None:
                connection.execute(
                    "INSERT INTO run_samples (run_id, snapshot) VALUES (?, ?)",
                    (str(run.id), CASE_LIST.dump_json(samples)),
                )
        return True

    def run_samples(self, run_id: UUID) -> list[Case] | None:
        with self.connection() as connection:
            row = connection.execute(
                "SELECT snapshot FROM run_samples WHERE run_id = ?",
                (str(run_id),),
            ).fetchone()
        return CASE_LIST.validate_json(row[0]) if row else None

    def save_score(self, run: Run, evidence: Evidence) -> bool:
        # The unscored response is already durable even if the adapter crashes.
        with self.connection() as connection:
            updated = connection.execute(
                "UPDATE runs SET snapshot = ? WHERE id = ? AND active = 1 AND lease_until > ?",
                (run.model_dump_json(), str(run.id), time()),
            )
            if updated.rowcount != 1:
                return False
            if (
                connection.execute(
                    "UPDATE evidence SET snapshot = ? WHERE run_id = ? AND sequence = ?",
                    (evidence.model_dump_json(), str(run.id), evidence.sequence),
                ).rowcount
                != 1
            ):
                raise sqlite3.IntegrityError("Missing recorded answer")
        return True

    def finish(self, run: Run) -> None:
        with self.connection() as connection:
            connection.execute(
                "UPDATE runs SET snapshot = ?, active = 0 WHERE id = ? AND active = 1 AND lease_until > ?",
                (run.model_dump_json(), str(run.id), time()),
            )

    def run_evidence(self, run_id: UUID) -> tuple[list[Evidence], list[Performance]]:
        with self.connection() as connection:
            connection.execute("BEGIN")
            evidence = connection.execute(
                "SELECT snapshot FROM evidence WHERE run_id = ? ORDER BY sequence",
                (str(run_id),),
            ).fetchall()
            metrics = connection.execute(
                "SELECT snapshot FROM metrics WHERE run_id = ? ORDER BY rowid",
                (str(run_id),),
            ).fetchall()
        return (
            [Evidence.model_validate_json(row[0]) for row in evidence],
            [Performance.model_validate_json(row[0]) for row in metrics],
        )
