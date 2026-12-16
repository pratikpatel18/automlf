import uuid
from datetime import datetime

from sqlalchemy import CHAR, REAL, BigInteger, ForeignKey, Index, String, Text
from sqlalchemy.dialects.postgresql import INET
from sqlalchemy.orm import Mapped, mapped_column

from automl_forge.db.base import Base, created_at


class Deployment(Base):
    __tablename__ = "deployments"

    id: Mapped[uuid.UUID] = mapped_column(primary_key=True, default=uuid.uuid4)
    owner_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("users.id", ondelete="CASCADE"))
    job_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("jobs.id", ondelete="CASCADE"))
    model_run_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("model_runs.id", ondelete="CASCADE"))
    mlflow_model_uri: Mapped[str] = mapped_column(Text)
    api_key_hash: Mapped[str] = mapped_column(CHAR(64))
    api_key_prefix: Mapped[str] = mapped_column(String(12))
    status: Mapped[str] = mapped_column(String(16), default="active", server_default="active")
    request_count: Mapped[int] = mapped_column(BigInteger, default=0, server_default="0")
    created_at: Mapped[datetime] = created_at()


class PredictionLog(Base):
    __tablename__ = "prediction_logs"
    __table_args__ = (Index("ix_prediction_logs_dep_created", "deployment_id", "created_at"),)

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True, autoincrement=True)
    deployment_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("deployments.id", ondelete="CASCADE")
    )
    features: Mapped[dict]
    prediction: Mapped[dict]
    latency_ms: Mapped[float | None] = mapped_column(REAL)
    created_at: Mapped[datetime] = created_at()


class AuditEvent(Base):
    """Security audit trail (logins, downloads, ...). Not the data-decision audit log."""

    __tablename__ = "audit_events"

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True, autoincrement=True)
    user_id: Mapped[uuid.UUID | None] = mapped_column(ForeignKey("users.id", ondelete="SET NULL"))
    event: Mapped[str] = mapped_column(String(48))
    ip: Mapped[str | None] = mapped_column(INET)
    user_agent: Mapped[str | None] = mapped_column(Text)
    details: Mapped[dict] = mapped_column(default=dict, server_default="{}")
    created_at: Mapped[datetime] = created_at()
