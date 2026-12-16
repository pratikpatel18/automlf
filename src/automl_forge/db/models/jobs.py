import uuid
from datetime import datetime

from sqlalchemy import (
    CHAR,
    REAL,
    BigInteger,
    CheckConstraint,
    Double,
    ForeignKey,
    Index,
    String,
    Text,
    UniqueConstraint,
    false,
    text,
)
from sqlalchemy.orm import Mapped, mapped_column

from automl_forge.db.base import Base, created_at


class Job(Base):
    __tablename__ = "jobs"
    __table_args__ = (
        CheckConstraint(
            "task_type in ('binary','multiclass','regression')", name="ck_jobs_task_type"
        ),
        CheckConstraint(
            "status in ('queued','running','succeeded','partial_success','failed','cancelled')",
            name="ck_jobs_status",
        ),
        Index("ix_jobs_owner_queued", "owner_id", text("queued_at DESC")),
        Index("ix_jobs_status", "status"),
        Index("ix_jobs_dataset", "dataset_id"),
    )

    id: Mapped[uuid.UUID] = mapped_column(primary_key=True, default=uuid.uuid4)
    owner_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("users.id", ondelete="CASCADE"))
    dataset_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("datasets.id", ondelete="CASCADE"))
    name: Mapped[str] = mapped_column(String(200))
    preset: Mapped[str] = mapped_column(String(100), default="balanced", server_default="balanced")
    config: Mapped[dict]
    resolved_plan: Mapped[dict | None]
    task_type: Mapped[str] = mapped_column(String(16))
    target: Mapped[str] = mapped_column(String(255))
    metric: Mapped[str] = mapped_column(String(32))
    status: Mapped[str] = mapped_column(String(20), default="queued", server_default="queued")
    cancel_requested: Mapped[bool] = mapped_column(default=False, server_default=false())
    prefect_flow_run_id: Mapped[uuid.UUID | None]
    mlflow_experiment_id: Mapped[str | None] = mapped_column(String(64))
    best_model_run_id: Mapped[uuid.UUID | None] = mapped_column(
        ForeignKey("model_runs.id", ondelete="SET NULL", use_alter=True, name="fk_jobs_best_run")
    )
    best_score: Mapped[float | None] = mapped_column(Double)
    warnings: Mapped[list] = mapped_column(default=list, server_default="[]")
    error: Mapped[str | None] = mapped_column(Text)
    queued_at: Mapped[datetime] = created_at()
    started_at: Mapped[datetime | None]
    finished_at: Mapped[datetime | None]
    duration_seconds: Mapped[float | None] = mapped_column(Double)


class JobStage(Base):
    __tablename__ = "job_stages"
    __table_args__ = (UniqueConstraint("job_id", "stage", name="uq_job_stages_job_stage"),)

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True, autoincrement=True)
    job_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("jobs.id", ondelete="CASCADE"))
    stage: Mapped[str] = mapped_column(String(16))
    order_index: Mapped[int] = mapped_column()
    status: Mapped[str] = mapped_column(String(16), default="pending", server_default="pending")
    progress: Mapped[float] = mapped_column(REAL, default=0.0, server_default="0")
    message: Mapped[str | None] = mapped_column(Text)
    started_at: Mapped[datetime | None]
    finished_at: Mapped[datetime | None]


class ModelRun(Base):
    __tablename__ = "model_runs"
    __table_args__ = (UniqueConstraint("job_id", "algorithm_key", name="uq_model_runs_job_algo"),)

    id: Mapped[uuid.UUID] = mapped_column(primary_key=True, default=uuid.uuid4)
    job_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("jobs.id", ondelete="CASCADE"))
    algorithm_key: Mapped[str] = mapped_column(String(64))
    status: Mapped[str] = mapped_column(String(16), default="pending", server_default="pending")
    sampled_rows: Mapped[int | None]
    trials_done: Mapped[int] = mapped_column(default=0, server_default="0")
    best_cv_so_far: Mapped[float | None] = mapped_column(Double)
    best_params: Mapped[dict | None]
    cv_mean: Mapped[float | None] = mapped_column(Double)
    cv_std: Mapped[float | None] = mapped_column(Double)
    test_score: Mapped[float | None] = mapped_column(Double)
    test_metrics: Mapped[dict | None]
    fit_seconds: Mapped[float | None] = mapped_column(Double)
    inference_ms_per_1k: Mapped[float | None] = mapped_column(Double)
    model_size_bytes: Mapped[int | None] = mapped_column(BigInteger)
    rank: Mapped[int | None]
    mlflow_run_id: Mapped[str | None] = mapped_column(String(64))
    model_key: Mapped[str | None] = mapped_column(Text)
    error: Mapped[str | None] = mapped_column(Text)
    started_at: Mapped[datetime | None]
    finished_at: Mapped[datetime | None]


class CleaningAction(Base):
    __tablename__ = "cleaning_actions"
    __table_args__ = (
        CheckConstraint("decided_by in ('user','auto','system')", name="ck_cleaning_decided_by"),
        Index("ix_cleaning_actions_job_seq", "job_id", "seq"),
    )

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True, autoincrement=True)
    job_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("jobs.id", ondelete="CASCADE"))
    seq: Mapped[int]
    stage: Mapped[str] = mapped_column(String(16))
    action: Mapped[str] = mapped_column(String(48))
    column_name: Mapped[str | None] = mapped_column(String(255))
    decided_by: Mapped[str] = mapped_column(String(8))
    reason: Mapped[str] = mapped_column(Text)
    params: Mapped[dict] = mapped_column(default=dict, server_default="{}")
    rows_affected: Mapped[int | None]
    created_at: Mapped[datetime] = created_at()


class Artifact(Base):
    __tablename__ = "artifacts"

    id: Mapped[uuid.UUID] = mapped_column(primary_key=True, default=uuid.uuid4)
    job_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("jobs.id", ondelete="CASCADE"))
    kind: Mapped[str] = mapped_column(String(32))
    name: Mapped[str] = mapped_column(String(255))
    storage_key: Mapped[str] = mapped_column(Text)
    content_type: Mapped[str | None] = mapped_column(String(100))
    size_bytes: Mapped[int | None] = mapped_column(BigInteger)
    sha256: Mapped[str | None] = mapped_column(CHAR(64))
    meta: Mapped[dict | None]
    created_at: Mapped[datetime] = created_at()


class Export(Base):
    __tablename__ = "exports"

    job_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("jobs.id", ondelete="CASCADE"), primary_key=True
    )
    storage_key: Mapped[str] = mapped_column(Text)
    size_bytes: Mapped[int] = mapped_column(BigInteger)
    sha256: Mapped[str] = mapped_column(CHAR(64))
    self_test_passed: Mapped[bool] = mapped_column(default=False, server_default=false())
    download_count: Mapped[int] = mapped_column(default=0, server_default="0")
    created_at: Mapped[datetime] = created_at()
