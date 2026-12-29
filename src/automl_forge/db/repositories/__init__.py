import uuid
from datetime import UTC, datetime
from typing import Generic, TypeVar

from sqlalchemy import desc, func, select
from sqlalchemy.orm import Session
from sqlalchemy.sql.elements import ColumnElement

from automl_forge.common.enums import JOB_TERMINAL, JOB_TRANSITIONS, JobStatus, check_transition
from automl_forge.common.errors import NotFoundError
from automl_forge.db.base import Base
from automl_forge.db.models import Dataset, Deployment, Job, MenuPreset

T = TypeVar("T", bound=Base)


def job_lock(job_id: uuid.UUID) -> ColumnElement[int]:
    """Key of the Postgres advisory lock the worker holds for as long as it works on a job."""
    return func.hashtextextended(str(job_id), 0)


class OwnedRepository(Generic[T]):  # noqa: UP046 (PEP 695 needs py3.12)
    """CRUD scoped by owner_id. Another user's row looks like a missing row (API -> 404)."""

    model: type[T]
    order_by: str = "created_at"

    def __init__(self, session: Session):
        self.session = session

    def add(self, obj: T) -> T:
        self.session.add(obj)
        self.session.flush()
        return obj

    def _visible(self) -> list[ColumnElement[bool]]:
        """Extra WHERE clauses every read applies (e.g. hide soft-deleted rows)."""
        return []

    def get(self, id: uuid.UUID, owner_id: uuid.UUID) -> T | None:
        return self.session.scalar(
            select(self.model).where(
                self.model.id == id,  # type: ignore[attr-defined]
                self.model.owner_id == owner_id,  # type: ignore[attr-defined]
                *self._visible(),
            )
        )

    def list(self, owner_id: uuid.UUID, limit: int = 20, offset: int = 0) -> tuple[list[T], int]:
        col = self.model.owner_id  # type: ignore[attr-defined]
        total = self.session.scalar(
            select(func.count()).select_from(self.model).where(col == owner_id, *self._visible())
        )
        rows = self.session.scalars(
            select(self.model)
            .where(col == owner_id, *self._visible())
            .order_by(desc(getattr(self.model, self.order_by)))
            .limit(limit)
            .offset(offset)
        ).all()
        return list(rows), total or 0

    def delete(self, obj: T) -> None:
        self.session.delete(obj)
        self.session.flush()


class DatasetRepository(OwnedRepository[Dataset]):
    model = Dataset

    def _visible(self) -> list[ColumnElement[bool]]:
        return [Dataset.status != "deleted"]

    def find_duplicate(self, owner_id: uuid.UUID, sha256: str) -> Dataset | None:
        return self.session.scalar(
            select(Dataset)
            .where(Dataset.owner_id == owner_id, Dataset.sha256 == sha256, *self._visible())
            .order_by(Dataset.created_at)
            .limit(1)
        )


class PresetRepository(OwnedRepository[MenuPreset]):
    model = MenuPreset


class DeploymentRepository(OwnedRepository[Deployment]):
    model = Deployment


class JobRepository(OwnedRepository[Job]):
    model = Job
    order_by = "queued_at"

    def transition(self, job_id: uuid.UUID, new: JobStatus) -> Job:
        """System-level state change (worker/orchestrator); enforces DATABASE.md §3."""
        job = self.session.get(Job, job_id, with_for_update=True, populate_existing=True)
        if job is None:
            raise NotFoundError(f"Job {job_id} not found")
        check_transition(JOB_TRANSITIONS, JobStatus(job.status), new)
        now = datetime.now(UTC)
        if new == JobStatus.RUNNING:
            job.started_at = now
        if new in JOB_TERMINAL:
            job.finished_at = now
            job.duration_seconds = (now - (job.started_at or job.queued_at)).total_seconds()
        job.status = new.value
        self.session.flush()
        return job
