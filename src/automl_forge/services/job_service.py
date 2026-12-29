"""Jobs: create (validate, quota, queue), list, status, cancel, rerun, delete (API.md §5)."""

import uuid
from contextlib import suppress
from datetime import UTC, datetime
from typing import Any

import structlog
from sqlalchemy import func, select, update
from sqlalchemy.orm import Session

from automl_forge.common.config import Settings
from automl_forge.common.enums import JOB_TERMINAL, STAGE_ORDER, JobStatus
from automl_forge.common.errors import (
    ConflictError,
    NotFoundError,
    ServiceUnavailableError,
    ValidationFailed,
)
from automl_forge.core.job_config import JobConfig, resolve_defaults
from automl_forge.db.models import Job, JobStage, ModelRun, User
from automl_forge.db.repositories import JobRepository, job_lock
from automl_forge.services.audit import record_event
from automl_forge.services.dataset_service import DatasetService
from automl_forge.services.job_plan_service import JobPlanService
from automl_forge.storage.s3 import S3Storage

log = structlog.get_logger()
ACTIVE = (JobStatus.QUEUED.value, JobStatus.RUNNING.value)
WORKER_LOST = (
    "The worker stopped in the middle of this run: it was restarted or ran out of memory. "
    "Run the job again; if it keeps happening, use fewer rows or fewer models."
)


def _end(session: Session, job_id: uuid.UUID, status: JobStatus, error: str | None = None) -> None:
    """Ends a job no worker is working on, with the stages and model runs it leaves open."""
    job = JobRepository(session).transition(job_id, status)
    job.error = error
    now = datetime.now(UTC)
    for model, old, values in (
        (JobStage, ("running",), {"status": "failed", "message": error}),
        (JobStage, ("pending",), {"status": "skipped", "message": "not run"}),
        (ModelRun, ("pending", "running"), {"status": "cancelled"}),
    ):
        session.execute(
            update(model)
            .where(model.job_id == job_id, model.status.in_(old))
            .values(finished_at=now, **values)
        )


def fail_dead_jobs(session: Session, owner_id: uuid.UUID | None = None) -> None:
    """A `running` job whose worker died would look busy, and use up its owner's limit, for ever.
    The worker holds the job's lock while it runs (`DbStore.working`): a free lock means dead."""
    running = select(Job.id).where(Job.status == JobStatus.RUNNING.value)
    if owner_id:
        running = running.where(Job.owner_id == owner_id)
    for job_id in session.scalars(running).all():
        if not session.scalar(select(func.pg_try_advisory_xact_lock(job_lock(job_id)))):
            continue
        # look again: it may have ended normally between the two queries
        job = session.get(Job, job_id, with_for_update=True, populate_existing=True)
        if job and job.status == JobStatus.RUNNING.value:
            log.warning("job_worker_lost", job_id=str(job_id))
            asked = job.cancel_requested
            _end(session, job_id, JobStatus.CANCELLED if asked else JobStatus.FAILED, WORKER_LOST)
    session.commit()


class JobService:
    def __init__(self, session: Session, settings: Settings, storage: S3Storage):
        self.session, self.settings, self.storage = session, settings, storage
        self.jobs = JobRepository(session)
        self.datasets = DatasetService(session, settings, storage)
        self.plans = JobPlanService(session, settings, storage)

    # -- reads --------------------------------------------------------------------------------
    def get(self, owner: User, job_id: uuid.UUID) -> Job:
        fail_dead_jobs(self.session, owner.id)
        job = self.jobs.get(job_id, owner.id)
        if job is None:
            raise NotFoundError("Job not found")
        return job

    def list_jobs(
        self,
        owner: User,
        limit: int,
        offset: int,
        status: str | None = None,
        dataset_id: uuid.UUID | None = None,
    ) -> tuple[list[Job], int]:
        fail_dead_jobs(self.session, owner.id)
        where = [Job.owner_id == owner.id]
        if status:
            where.append(Job.status == status)
        if dataset_id:
            where.append(Job.dataset_id == dataset_id)
        total = self.session.scalar(select(func.count()).select_from(Job).where(*where))
        rows = self.session.scalars(
            select(Job).where(*where).order_by(Job.queued_at.desc()).limit(limit).offset(offset)
        ).all()
        return list(rows), total or 0

    def status(self, owner: User, job_id: uuid.UUID) -> dict[str, Any]:
        job = self.get(owner, job_id)
        now = datetime.now(UTC)
        stages = self.session.scalars(
            select(JobStage).where(JobStage.job_id == job.id).order_by(JobStage.order_index)
        )
        runs = self.session.scalars(
            select(ModelRun).where(ModelRun.job_id == job.id).order_by(ModelRun.algorithm_key)
        )
        return {
            "id": job.id,
            "status": job.status,
            "elapsed_seconds": job.duration_seconds
            if job.duration_seconds is not None
            else (now - (job.started_at or job.queued_at)).total_seconds(),
            "stages": [
                {
                    "stage": s.stage,
                    "status": s.status,
                    "progress": s.progress if s.status == "running" else None,
                    "message": s.message,
                    "duration_seconds": (s.finished_at - s.started_at).total_seconds()
                    if s.started_at and s.finished_at
                    else None,
                }
                for s in stages
            ],
            "models": [
                {
                    "algorithm_key": r.algorithm_key,
                    "status": r.status,
                    "trials_done": r.trials_done,
                    "cv_mean": r.cv_mean,
                    "best_cv_so_far": r.best_cv_so_far if r.status == "running" else None,
                }
                for r in runs
            ],
        }

    # -- writes -------------------------------------------------------------------------------
    def create(self, owner: User, config: JobConfig, ip: str | None, ua: str | None) -> Job:
        dataset = self.datasets.get(owner, config.dataset_id)  # 404 for someone else's dataset
        fail_dead_jobs(self.session, owner.id)
        self._check_limit(owner)
        plan = self.plans.plan(owner, config)  # V-01...V-15 on the real cleaner/splitter
        if plan["errors"]:
            raise ValidationFailed("The configuration has errors", plan["errors"])
        # planning takes seconds: a second request in that time waits here and counts this job
        self.session.execute(
            select(User.id).where(User.id == owner.id).with_for_update(key_share=True)
        )
        self._check_limit(owner)
        task = plan["task_type"]
        job = self.jobs.add(
            Job(
                owner_id=owner.id,
                dataset_id=dataset.id,
                name=config.name or f"{dataset.name} - {config.target}",
                preset=config.preset,
                config=config.model_dump(mode="json"),
                task_type=task,
                target=config.target,
                metric=resolve_defaults(config, task).evaluation.metric or "",
                warnings=plan["warnings"],
            )
        )
        for i, name in enumerate(STAGE_ORDER):
            self.session.add(JobStage(job_id=job.id, stage=name, order_index=i))
        record_event(self.session, owner.id, "job_create", ip, ua, {"job_id": str(job.id)})
        self.session.commit()  # the worker must find the row before the run starts
        self._queue(job)
        return job

    def _check_limit(self, owner: User) -> None:
        """V-16"""
        active = self.session.scalar(
            select(func.count())
            .select_from(Job)
            .where(Job.owner_id == owner.id, Job.status.in_(ACTIVE))
        )
        if (active or 0) >= self.settings.max_active_jobs_per_user:
            raise ValidationFailed(
                "Too many active jobs",
                [
                    {
                        "rule": "V-16",
                        "message": f"You already have {active} queued or running jobs "
                        f"(limit {self.settings.max_active_jobs_per_user}). Wait or cancel one.",
                    }
                ],
            )

    def _queue(self, job: Job) -> None:
        try:
            # lazy (Prefect is heavy) and inside the try: an import failure must not strand the job
            from automl_forge.orchestration.submit import submit

            submit(self.session, job.id)
            self.session.commit()
        except Exception as exc:
            log.error("queue_failed", job_id=str(job.id), error=str(exc))
            self.session.rollback()
            self.session.delete(self.session.get(Job, job.id))  # it never ran: drop it
            self.session.commit()
            raise ServiceUnavailableError(
                "The job could not be queued. Please try again in a moment."
            ) from exc
        self.session.refresh(job)

    def cancel(self, owner: User, job_id: uuid.UUID, ip: str | None, ua: str | None) -> Job:
        self.get(owner, job_id)  # 404 for someone else's job
        job = self._stop(job_id)
        record_event(self.session, owner.id, "job_cancel", ip, ua, {"job_id": str(job.id)})
        self.session.commit()
        return job

    def _stop(self, job_id: uuid.UUID) -> Job:
        """A running job is asked to stop: the flow polls the flag once a second. A queued one ends
        at once, because the worker that would see the flag may be busy or down."""
        job = self.session.get(Job, job_id, with_for_update=True, populate_existing=True)
        if job is None:
            raise NotFoundError("Job not found")
        if JobStatus(job.status) in JOB_TERMINAL:
            raise ConflictError(f"The job already finished ({job.status})")
        job.cancel_requested = True
        if job.status == JobStatus.QUEUED.value:
            _end(self.session, job_id, JobStatus.CANCELLED)
        return job

    def rerun(self, owner: User, job_id: uuid.UUID, ip: str | None, ua: str | None) -> Job:
        job = self.get(owner, job_id)
        return self.create(owner, JobConfig.model_validate(job.config), ip, ua)

    def delete(self, owner: User, job_id: uuid.UUID, ip: str | None, ua: str | None) -> None:
        job = self.get(owner, job_id)
        if JobStatus(job.status) not in JOB_TERMINAL:
            raise ConflictError("Cancel the job before deleting it")
        folder = f"{job.owner_id}/{job.id}"  # drift reports are in it too, and have no row
        for bucket in (self.settings.s3_bucket_artifacts, self.settings.s3_bucket_exports):
            try:
                self.storage.delete_folder(bucket, folder)
            except Exception as exc:  # an orphaned object is harmless; a stuck job row is not
                log.warning("delete_object_failed", bucket=bucket, key=folder, error=str(exc))
        record_event(self.session, owner.id, "job_delete", ip, ua, {"job_id": str(job.id)})
        self.session.delete(job)
        self.session.commit()

    def purge_dataset_jobs(
        self, owner: User, dataset_id: uuid.UUID, ip: str | None, ua: str | None
    ) -> None:
        """Dataset delete (API.md §3): finished jobs go with it, active ones are asked to stop
        (their files are removed by the job delete / cleanup script once they end)."""
        fail_dead_jobs(self.session, owner.id)
        for job in self.session.scalars(
            select(Job).where(Job.owner_id == owner.id, Job.dataset_id == dataset_id)
        ).all():
            if JobStatus(job.status) in JOB_TERMINAL:
                self.delete(owner, job.id, ip, ua)
            else:
                with suppress(ConflictError):  # it ended just now: the cleanup script takes it
                    self._stop(job.id)
        self.session.commit()
