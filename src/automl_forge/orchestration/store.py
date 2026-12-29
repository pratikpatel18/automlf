"""Where a pipeline run reports to: job status, stages, model runs, artifacts.

`Store` is the no-database implementation (`--local`): it keeps everything in memory so tests and
the local flow need no Postgres or MinIO. `DbStore` writes to Postgres and MinIO. Both expose the
same methods, so the flow is identical in both modes.

Every DbStore write is its own short transaction: a progress update must be visible to the API
while the job is still running, and a failed update must not roll back anything else.
"""

from __future__ import annotations

import hashlib
import mimetypes
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import structlog
from sqlalchemy import func, select, update
from sqlalchemy.orm import Session, sessionmaker

from automl_forge.common.config import Settings, get_settings
from automl_forge.common.enums import JOB_TERMINAL, STAGE_ORDER, JobStatus
from automl_forge.core.agents.trainer import ModelResult
from automl_forge.core.job_config import JobConfig
from automl_forge.db.models import (
    Artifact,
    CleaningAction,
    Dataset,
    Export,
    Job,
    JobStage,
    ModelRun,
)
from automl_forge.db.repositories import JobRepository, job_lock
from automl_forge.db.session import get_engine
from automl_forge.storage.s3 import S3Storage

log = structlog.get_logger()
KINDS = {
    "profile.json": "profile_json",
    "eda.json": "eda_json",
    "eda_report.html": "eda_html",
    "cleaned.csv": "cleaned_csv",
    "cleaned.parquet": "cleaned_parquet",
    "audit.json": "audit_log",
    "split_indices.json": "split_indices",
    "resolved_plan.json": "resolved_plan",
    "leaderboard.csv": "leaderboard",
    "leaderboard.json": "leaderboard",
    "pipeline.joblib": "model",
    "shap_values.npz": "shap",
    "top_features.json": "shap",
    "report.html": "report_html",
    "report.pdf": "report_pdf",
    "model_card.md": "model_card",
}


def artifact_kind(rel: Path) -> str:
    if rel.name in KINDS:
        return KINDS[rel.name]
    return "plot" if "plots" in rel.parts else "other"


@dataclass
class JobSpec:
    job_id: str
    config: JobConfig
    target: str
    task_type: str | None  # None: derive it from the target column
    metric: str | None
    name: str = ""
    file: Path | None = None  # local mode: the input file


class Store:
    """In-memory store: records what happened, writes nothing anywhere."""

    def __init__(self) -> None:
        self.events: list[tuple[Any, ...]] = []
        self.cancel = False  # tests flip this to ask for a cancel

    # -- reading ------------------------------------------------------------------------------
    def fetch_dataset(self, spec: JobSpec, workdir: Path) -> Path:
        if spec.file is None:
            raise ValueError("local mode needs an input file")
        return spec.file

    def is_cancelled(self) -> bool:
        return self.cancel

    # -- stages -------------------------------------------------------------------------------
    def init_stages(self) -> None:
        self.events += [("stage", s, "pending") for s in STAGE_ORDER]

    def start(self) -> None:
        """queued -> running."""
        self.events.append(("job", "running"))

    def stage_start(self, name: str) -> None:
        self.events.append(("stage", name, "running"))

    def stage_end(self, name: str, status: str, message: str = "") -> None:
        self.events.append(("stage", name, status, message))

    def stage_progress(self, name: str, progress: float, message: str = "") -> None:
        self.events.append(("progress", name, progress, message))

    # -- model runs ---------------------------------------------------------------------------
    def model_run_start(self, algorithm: str) -> None:
        self.events.append(("run", algorithm, "running"))

    def model_run_progress(self, algorithm: str, trials_done: int, best: float | None) -> None:
        self.events.append(("trial", algorithm, trials_done, best))

    def model_run_finish(self, algorithm: str, result: ModelResult, model_key: str | None) -> None:
        self.events.append(("run", algorithm, result.status))

    def model_runs_ranked(self, ranks: dict[str, int], mlflow_ids: dict[str, str | None]) -> None:
        self.events.append(("ranked", ranks))

    def cancel_open_runs(self) -> None:
        self.events.append(("runs_cancelled",))

    # -- outputs ------------------------------------------------------------------------------
    def save_audit(self, entries: list[Any]) -> None:
        self.events.append(("audit", len(entries)))

    def save_files(self, workdir: Path, subdir: str) -> list[str]:
        """Uploads `workdir/subdir/**`. Returns the storage keys."""
        self.events.append(("files", subdir))
        return []

    def save_export(self, zip_path: Path, sha256: str) -> str | None:
        self.events.append(("export", zip_path.name, sha256))
        return None

    def set_plan(self, plan: dict[str, Any]) -> None:
        self.events.append(("plan",))

    def set_experiment(self, experiment_id: str | None) -> None:
        self.events.append(("experiment", experiment_id))

    def finish(
        self,
        status: JobStatus,
        *,
        error: str | None = None,
        best_algorithm: str | None = None,
        best_score: float | None = None,
        warnings: list[dict[str, Any]] | None = None,
    ) -> None:
        self.events.append(("job", status.value, error, best_algorithm))


class DbStore(Store):
    def __init__(
        self,
        job_id: str | uuid.UUID,
        settings: Settings | None = None,
        storage: S3Storage | None = None,
    ) -> None:
        super().__init__()
        self.job_id = uuid.UUID(str(job_id))
        self.settings = settings or get_settings()
        self.storage = storage or S3Storage(self.settings)
        self._sessions = sessionmaker(get_engine(), expire_on_commit=False)
        self._owner: uuid.UUID | None = None

    @contextmanager
    def working(self) -> Iterator[None]:
        """Holds the job's lock during the run. Postgres drops it when this process dies, so the
        API can tell a dead run from a slow one (`fail_dead_jobs`).

        shortcut: a Postgres restart drops it too, and the run is then given up; add a heartbeat
        column if jobs have to survive that."""
        with get_engine().connect() as conn:
            conn.detach()  # closed for real below, never back in the pool with the lock on it
            conn.execute(select(func.pg_advisory_lock(job_lock(self.job_id))))
            conn.commit()  # the lock belongs to the connection, not to the transaction
            yield

    # -- reading ------------------------------------------------------------------------------
    def is_over(self) -> bool:
        """The job has ended, or is gone: cancelled in the queue, or given up by the API."""
        with self._sessions() as s:
            status = s.scalar(select(Job.status).where(Job.id == self.job_id))
        return status is None or JobStatus(status) in JOB_TERMINAL

    def load_spec(self) -> JobSpec:
        with self._sessions() as s:
            job = s.get(Job, self.job_id)
            if job is None:
                raise LookupError(f"job {self.job_id} not found")
            self._owner = job.owner_id
            return JobSpec(
                str(job.id),
                JobConfig.model_validate(job.config),
                job.target,
                job.task_type,
                job.metric,
                job.name,
            )

    def fetch_dataset(self, spec: JobSpec, workdir: Path) -> Path:
        with self._sessions() as s:
            job = s.get(Job, self.job_id)
            ds = s.get(Dataset, job.dataset_id) if job else None
            if ds is None or not ds.parquet_key:
                raise LookupError("the dataset of this job is gone")
            key = ds.parquet_key
        path = workdir / "input.parquet"
        path.write_bytes(self.storage.download(self.settings.s3_bucket_datasets, key))
        return path

    def is_cancelled(self) -> bool:
        with self._sessions() as s:
            asked = s.scalar(select(Job.cancel_requested).where(Job.id == self.job_id))
        return bool(asked) or self.is_over()

    # -- stages -------------------------------------------------------------------------------
    def _stage(self, s: Session, name: str, **values: Any) -> None:
        s.execute(
            update(JobStage)
            .where(JobStage.job_id == self.job_id, JobStage.stage == name)
            .values(**values)
        )

    def init_stages(self) -> None:
        with self._sessions.begin() as s:
            have = set(s.scalars(select(JobStage.stage).where(JobStage.job_id == self.job_id)))
            for i, name in enumerate(STAGE_ORDER):
                if name not in have:
                    s.add(JobStage(job_id=self.job_id, stage=name, order_index=i))

    def start(self) -> None:
        with self._sessions.begin() as s:
            JobRepository(s).transition(self.job_id, JobStatus.RUNNING)

    def stage_start(self, name: str) -> None:
        # also the retry path: a stage that failed on a transient error starts again
        with self._sessions.begin() as s:
            self._stage(
                s,
                name,
                status="running",
                started_at=datetime.now(UTC),
                finished_at=None,
                progress=0.0,
                message=None,
            )

    def stage_end(self, name: str, status: str, message: str = "") -> None:
        with self._sessions.begin() as s:
            done = {"progress": 1.0} if status == "succeeded" else {}
            self._stage(
                s,
                name,
                status=status,
                message=message[:1000] or None,
                finished_at=datetime.now(UTC),
                **done,
            )

    def stage_progress(self, name: str, progress: float, message: str = "") -> None:
        with self._sessions.begin() as s:
            self._stage(s, name, progress=progress, message=message[:1000] or None)

    # -- model runs ---------------------------------------------------------------------------
    def _run(self, s: Session, algorithm: str) -> ModelRun:
        run = s.scalar(
            select(ModelRun).where(
                ModelRun.job_id == self.job_id, ModelRun.algorithm_key == algorithm
            )
        )
        if run is None:
            run = ModelRun(job_id=self.job_id, algorithm_key=algorithm)
            s.add(run)
        return run

    def model_run_start(self, algorithm: str) -> None:
        with self._sessions.begin() as s:
            run = self._run(s, algorithm)
            run.status, run.started_at = "running", datetime.now(UTC)

    def model_run_progress(self, algorithm: str, trials_done: int, best: float | None) -> None:
        with self._sessions.begin() as s:
            run = self._run(s, algorithm)
            run.trials_done, run.best_cv_so_far = trials_done, best

    def model_run_finish(self, algorithm: str, result: ModelResult, model_key: str | None) -> None:
        test = result.test_metrics
        with self._sessions.begin() as s:
            run = self._run(s, algorithm)
            run.status = result.status
            run.error = result.error
            run.trials_done = result.n_trials
            run.sampled_rows = result.sampled_rows
            run.best_params = result.params or None
            run.cv_mean, run.cv_std = result.cv_mean, result.cv_std
            run.test_metrics = test or None
            run.fit_seconds = result.fit_seconds
            run.inference_ms_per_1k = result.latency_ms_per_1000
            run.model_size_bytes = result.size_bytes
            run.model_key = model_key
            run.finished_at = datetime.now(UTC)

    def model_runs_ranked(self, ranks: dict[str, int], mlflow_ids: dict[str, str | None]) -> None:
        with self._sessions.begin() as s:
            for algo, rank in ranks.items():
                run = self._run(s, algo)
                run.rank, run.mlflow_run_id = rank, mlflow_ids.get(algo)

    def set_test_scores(self, scores: dict[str, float | None]) -> None:
        with self._sessions.begin() as s:
            for algo, score in scores.items():
                self._run(s, algo).test_score = score

    def cancel_open_runs(self) -> None:
        with self._sessions.begin() as s:
            s.execute(
                update(ModelRun)
                .where(ModelRun.job_id == self.job_id, ModelRun.status.in_(("pending", "running")))
                .values(status="cancelled", finished_at=datetime.now(UTC))
            )

    # -- outputs ------------------------------------------------------------------------------
    def _owner_id(self) -> uuid.UUID:
        if self._owner is None:
            with self._sessions() as s:
                self._owner = s.scalar(select(Job.owner_id).where(Job.id == self.job_id))
        if self._owner is None:
            raise LookupError(f"job {self.job_id} not found")
        return self._owner

    def save_audit(self, entries: list[Any]) -> None:
        if not entries:
            return
        with self._sessions.begin() as s:
            seq = len(
                s.scalars(
                    select(CleaningAction.id).where(CleaningAction.job_id == self.job_id)
                ).all()
            )
            for e in entries:
                d = dict(e) if isinstance(e, dict) else asdict(e)
                seq += 1
                s.add(
                    CleaningAction(
                        job_id=self.job_id,
                        seq=seq,
                        stage=d["stage"],
                        action=d["action"],
                        column_name=d["column"],
                        decided_by=d["decided_by"],
                        reason=d["reason"],
                        params=d["params"],
                        rows_affected=d["rows_affected"],
                    )
                )

    def save_files(self, workdir: Path, subdir: str) -> list[str]:
        """Uploads `workdir/subdir/**` to the artifacts bucket and records an `artifacts` row per
        file. Idempotent per storage key, so a retried upload does not duplicate rows."""
        base = workdir / subdir
        keys = []
        for f in sorted(p for p in base.rglob("*") if p.is_file()):
            rel = f.relative_to(workdir)
            key = f"{self._owner_id()}/{self.job_id}/{rel.as_posix()}"
            data = f.read_bytes()
            ctype = mimetypes.guess_type(f.name)[0] or "application/octet-stream"
            self.storage.upload(self.settings.s3_bucket_artifacts, key, data, ctype)
            with self._sessions.begin() as s:
                row = s.scalar(
                    select(Artifact).where(
                        Artifact.job_id == self.job_id, Artifact.storage_key == key
                    )
                )
                row = row or Artifact(
                    job_id=self.job_id, storage_key=key, name=f.name, kind=artifact_kind(rel)
                )
                row.content_type, row.size_bytes = ctype, len(data)
                row.sha256 = hashlib.sha256(data).hexdigest()
                row.meta = {"path": rel.as_posix()}
                s.add(row)
            keys.append(key)
        return keys

    def save_export(self, zip_path: Path, sha256: str) -> str | None:
        key = f"{self._owner_id()}/{self.job_id}/{zip_path.name}"
        data = zip_path.read_bytes()
        self.storage.upload(self.settings.s3_bucket_exports, key, data, "application/zip")
        with self._sessions.begin() as s:
            row = s.get(Export, self.job_id) or Export(
                job_id=self.job_id, storage_key=key, size_bytes=len(data), sha256=sha256
            )
            row.storage_key, row.size_bytes, row.sha256 = key, len(data), sha256
            row.self_test_passed = True  # build_package raises if its self-test fails
            s.add(row)
        return key

    def set_plan(self, plan: dict[str, Any]) -> None:
        with self._sessions.begin() as s:
            s.execute(update(Job).where(Job.id == self.job_id).values(resolved_plan=plan))

    def set_experiment(self, experiment_id: str | None) -> None:
        with self._sessions.begin() as s:
            s.execute(
                update(Job).where(Job.id == self.job_id).values(mlflow_experiment_id=experiment_id)
            )  # noqa: E501

    def finish(
        self,
        status: JobStatus,
        *,
        error: str | None = None,
        best_algorithm: str | None = None,
        best_score: float | None = None,
        warnings: list[dict[str, Any]] | None = None,
    ) -> None:
        with self._sessions.begin() as s:
            job = s.get(Job, self.job_id, with_for_update=True)
            if job is None or JobStatus(job.status) in JOB_TERMINAL:
                return  # the API ended it meanwhile
            JobRepository(s).transition(self.job_id, status)
            job.error = error[:2000] if error else None
            job.best_score = best_score
            job.warnings = warnings or []
            if best_algorithm:
                run = self._run(s, best_algorithm)
                s.flush()
                job.best_model_run_id = run.id
