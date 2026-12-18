"""Results of a job: files written by the worker, served from MinIO (API.md §6, §7)."""

import json
import uuid
from datetime import UTC, datetime, timedelta
from typing import Any

from sqlalchemy import select
from sqlalchemy.orm import Session

from automl_forge.common.config import Settings
from automl_forge.common.enums import JOB_TERMINAL, JobStatus
from automl_forge.common.errors import ConflictError, NotFoundError
from automl_forge.db.models import Artifact, CleaningAction, Export, Job, ModelRun, User
from automl_forge.services.audit import record_event
from automl_forge.services.job_service import JobService
from automl_forge.storage.s3 import S3Storage

DONE = (JobStatus.SUCCEEDED.value, JobStatus.PARTIAL_SUCCESS.value)


class ResultService:
    def __init__(self, session: Session, settings: Settings, storage: S3Storage):
        self.session, self.settings, self.storage = session, settings, storage
        self.jobs = JobService(session, settings, storage)

    def _files(self, job: Job) -> dict[str, Artifact]:
        """Artifact rows by their path inside the job (e.g. `evaluation/leaderboard.json`)."""
        rows = self.session.scalars(select(Artifact).where(Artifact.job_id == job.id))
        return {(a.meta or {}).get("path", a.name): a for a in rows}

    def _need_done(self, job: Job) -> None:
        if job.status not in DONE:
            raise ConflictError(f"Results are not ready: the job is {job.status}")

    def _missing(self, job: Job, what: str) -> NotFoundError | ConflictError:
        if JobStatus(job.status) in JOB_TERMINAL:
            return NotFoundError(f"This job has no {what}")
        return ConflictError(f"The {what} is not ready yet: the job is {job.status}")

    def _json(self, art: Artifact) -> Any:
        return json.loads(self.storage.download(self.settings.s3_bucket_artifacts, art.storage_key))

    def _file_json(self, job: Job, path: str, what: str) -> Any:
        art = self._files(job).get(path)
        if art is None:
            raise self._missing(job, what)
        return self._json(art)

    def _link(self, art: Artifact, bucket: str) -> dict[str, Any]:
        secs = self.settings.presigned_url_seconds
        return {
            "url": self.storage.presign(bucket, art.storage_key, secs),
            "expires_at": datetime.now(UTC) + timedelta(seconds=secs),
        }

    # -- available as soon as their stage has finished -------------------------------------------
    def profile(self, owner: User, job_id: uuid.UUID) -> Any:
        return self._file_json(self.jobs.get(owner, job_id), "profile/profile.json", "profile")

    def eda(self, owner: User, job_id: uuid.UUID) -> Any:
        return self._file_json(self.jobs.get(owner, job_id), "profile/eda.json", "EDA")

    def plan(self, owner: User, job_id: uuid.UUID) -> Any:
        job = self.jobs.get(owner, job_id)
        if job.resolved_plan is None:
            raise self._missing(job, "plan")
        return job.resolved_plan

    def cleaning_log(self, owner: User, job_id: uuid.UUID) -> list[dict[str, Any]]:
        job = self.jobs.get(owner, job_id)
        rows = self.session.scalars(
            select(CleaningAction)
            .where(CleaningAction.job_id == job.id)
            .order_by(CleaningAction.seq)
        )
        return [
            {
                "seq": r.seq,
                "stage": r.stage,
                "action": r.action,
                "column": r.column_name,
                "decided_by": r.decided_by,
                "reason": r.reason,
                "params": r.params,
                "rows_affected": r.rows_affected,
            }
            for r in rows
        ]

    # -- need a finished job ----------------------------------------------------------------------
    def leaderboard(self, owner: User, job_id: uuid.UUID) -> Any:
        job = self.jobs.get(owner, job_id)
        self._need_done(job)
        return self._file_json(job, "evaluation/leaderboard.json", "leaderboard")

    def _run(self, job: Job, algorithm_key: str) -> ModelRun:
        run = self.session.scalar(
            select(ModelRun).where(
                ModelRun.job_id == job.id, ModelRun.algorithm_key == algorithm_key
            )
        )
        if run is None or run.status != "succeeded":
            raise NotFoundError(f"No trained model '{algorithm_key}' in this job")
        return run

    def _plots(self, job: Job, prefix: str) -> dict[str, Any]:
        return {
            path[len(prefix) : -len(".json")]: self._json(art)
            for path, art in self._files(job).items()
            if path.startswith(prefix) and path.endswith(".json")
        }

    def evaluation(self, owner: User, job_id: uuid.UUID, algorithm_key: str) -> dict[str, Any]:
        job = self.jobs.get(owner, job_id)
        self._need_done(job)
        run = self._run(job, algorithm_key)
        return {
            "algorithm_key": run.algorithm_key,
            "cv_mean": run.cv_mean,
            "cv_std": run.cv_std,
            "test_score": run.test_score,
            "test_metrics": run.test_metrics,
            "plots": self._plots(job, f"evaluation/plots/{run.algorithm_key}/"),
        }

    def explainability(
        self, owner: User, job_id: uuid.UUID, algorithm_key: str | None
    ) -> dict[str, Any]:
        job = self.jobs.get(owner, job_id)
        self._need_done(job)
        if algorithm_key is None:
            best = (
                self.session.get(ModelRun, job.best_model_run_id) if job.best_model_run_id else None
            )
            if best is None:
                raise NotFoundError("This job has no best model")
            algorithm_key = best.algorithm_key
        run = self._run(job, algorithm_key)
        folder = f"explain/{run.algorithm_key}/"
        top = self._files(job).get(folder + "top_features.json")
        if top is None:
            raise NotFoundError("This model has no explanation (explainability was off or failed)")
        return {**self._json(top), "plots": self._plots(job, folder + "plots/")}

    def report(self, owner: User, job_id: uuid.UUID, fmt: str) -> dict[str, Any]:
        job = self.jobs.get(owner, job_id)
        self._need_done(job)
        art = self._files(job).get(f"report/report.{fmt}")
        if art is None:
            raise NotFoundError(f"This job has no {fmt.upper()} report")
        return self._link(art, self.settings.s3_bucket_artifacts)

    def artifacts(self, owner: User, job_id: uuid.UUID) -> list[Artifact]:
        job = self.jobs.get(owner, job_id)
        return sorted(self._files(job).values(), key=lambda a: a.name)

    # -- the ZIP ----------------------------------------------------------------------------------
    def download(
        self, owner: User, job_id: uuid.UUID, ip: str | None, ua: str | None
    ) -> dict[str, Any]:
        job = self.jobs.get(owner, job_id)
        export = self.session.get(Export, job.id)
        if export is None:
            raise ConflictError("The export is not ready: the package stage has not succeeded")
        export.download_count += 1
        record_event(
            self.session, owner.id, "export_download", ip, ua,
            {"job_id": str(job.id), "sha256": export.sha256},
        )  # fmt: skip
        self.session.commit()
        secs = self.settings.presigned_url_seconds
        return {
            "url": self.storage.presign(self.settings.s3_bucket_exports, export.storage_key, secs),
            "expires_at": datetime.now(UTC) + timedelta(seconds=secs),
            "sha256": export.sha256,
            "size_bytes": export.size_bytes,
        }
