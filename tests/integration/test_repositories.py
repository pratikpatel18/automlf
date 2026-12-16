import uuid

import pytest
from sqlalchemy.orm import Session

from automl_forge.common.enums import JobStatus
from automl_forge.common.errors import InvalidStateTransition, NotFoundError
from automl_forge.db.models import Dataset, Job, User
from automl_forge.db.repositories import DatasetRepository, JobRepository

pytestmark = pytest.mark.integration


@pytest.fixture
def session(migrated_engine):
    with Session(migrated_engine) as s:
        yield s
        s.rollback()


def _user(session) -> User:
    u = User(email=f"{uuid.uuid4().hex[:8]}@Example.com", password_hash="x")
    session.add(u)
    session.flush()
    return u


def _dataset(repo, owner) -> Dataset:
    return repo.add(
        Dataset(
            owner_id=owner.id,
            name="d",
            original_filename="d.csv",
            file_format="csv",
            size_bytes=1,
            sha256="0" * 64,
            raw_key="k",
        )  # fmt: skip
    )


def _job(session, owner, dataset) -> Job:
    return JobRepository(session).add(
        Job(
            owner_id=owner.id,
            dataset_id=dataset.id,
            name="j",
            config={"a": 1},
            task_type="binary",
            target="y",
            metric="roc_auc",
        )  # fmt: skip
    )


def test_email_is_case_insensitive_unique(session):
    session.add(User(email="Same@Example.com", password_hash="x"))
    session.flush()
    session.add(User(email="same@example.COM", password_hash="x"))
    with pytest.raises(Exception, match="unique|duplicate"):
        session.flush()


def test_owner_scoping(session):
    a, b = _user(session), _user(session)
    repo = DatasetRepository(session)
    ds = _dataset(repo, a)
    assert repo.get(ds.id, a.id) is ds
    assert repo.get(ds.id, b.id) is None  # looks missing -> 404
    assert repo.list(b.id) == ([], 0)
    rows, total = repo.list(a.id)
    assert (len(rows), total) == (1, 1)
    repo.delete(ds)
    assert repo.get(ds.id, a.id) is None


def test_job_defaults_and_transitions(session):
    owner = _user(session)
    job = _job(session, owner, _dataset(DatasetRepository(session), owner))
    session.refresh(job)
    assert job.status == "queued"
    assert job.warnings == []

    repo = JobRepository(session)
    repo.transition(job.id, JobStatus.RUNNING)
    assert job.started_at is not None
    repo.transition(job.id, JobStatus.SUCCEEDED)
    assert job.finished_at is not None
    assert job.duration_seconds >= 0
    with pytest.raises(InvalidStateTransition):
        repo.transition(job.id, JobStatus.RUNNING)


def test_transition_unknown_job(session):
    with pytest.raises(NotFoundError):
        JobRepository(session).transition(uuid.uuid4(), JobStatus.RUNNING)


def test_db_rejects_bad_status(session):
    owner = _user(session)
    job = _job(session, owner, _dataset(DatasetRepository(session), owner))
    job.status = "bogus"
    with pytest.raises(Exception, match="ck_jobs_status"):
        session.flush()
