"""Retention and physical deletion (DATABASE.md §6, SECURITYCHECK S-PRIV-1/3).

Dataset delete is soft; this removes the stored objects and rows later. Everything here is
idempotent: running it twice, or after a crash, does no harm."""

from datetime import UTC, datetime, timedelta

import structlog
from sqlalchemy import delete, or_, select
from sqlalchemy.orm import Session

from automl_forge.common.config import Settings
from automl_forge.common.enums import JOB_TERMINAL, JobStatus
from automl_forge.db.models import (
    Artifact,
    AuditEvent,
    Dataset,
    Export,
    Job,
    PredictionLog,
    RefreshToken,
)
from automl_forge.storage.s3 import S3Storage

log = structlog.get_logger()
AUDIT_DAYS, PREDICTION_DAYS, TOKEN_DAYS = 180, 30, 7


def _remove(storage: S3Storage, bucket: str, key: str) -> bool:
    try:
        storage.delete(bucket, key)
        return True
    except Exception as exc:  # keep the row so the next run retries, never lose track of data
        log.warning("cleanup_object_failed", bucket=bucket, key=key, error=str(exc))
        return False


def _drop_mlflow_experiment(settings: Settings, experiment_id: str | None) -> None:
    if not experiment_id:
        return
    try:  # best effort: MLflow may be down; the experiment only holds metrics and params
        import mlflow

        mlflow.MlflowClient(settings.mlflow_tracking_uri).delete_experiment(experiment_id)
    except Exception as exc:
        log.warning("cleanup_mlflow_failed", experiment_id=experiment_id, error=str(exc))


def purge_deleted_datasets(session: Session, settings: Settings, storage: S3Storage) -> int:
    """Removes soft-deleted datasets with their jobs, artifacts, exports and MLflow experiments.
    A dataset whose jobs are still running waits for the next run."""
    purged = 0
    for ds in session.scalars(select(Dataset).where(Dataset.status == "deleted")).all():
        jobs = session.scalars(select(Job).where(Job.dataset_id == ds.id)).all()
        if any(JobStatus(j.status) not in JOB_TERMINAL for j in jobs):
            continue
        ok = True
        for job in jobs:
            for art in session.scalars(select(Artifact).where(Artifact.job_id == job.id)):
                ok &= _remove(storage, settings.s3_bucket_artifacts, art.storage_key)
            export = session.get(Export, job.id)
            if export:
                ok &= _remove(storage, settings.s3_bucket_exports, export.storage_key)
            _drop_mlflow_experiment(settings, job.mlflow_experiment_id)
        for key in (ds.raw_key, ds.parquet_key):
            if key:
                ok &= _remove(storage, settings.s3_bucket_datasets, key)
        if ok:
            session.delete(ds)  # jobs, stages, runs and artifact rows cascade
            purged += 1
    session.commit()
    return purged


def purge_old_rows(session: Session, now: datetime | None = None) -> dict[str, int]:
    now = now or datetime.now(UTC)
    out = {}
    for name, stmt in {
        "audit_events": delete(AuditEvent).where(
            AuditEvent.created_at < now - timedelta(days=AUDIT_DAYS)
        ),
        "prediction_logs": delete(PredictionLog).where(
            PredictionLog.created_at < now - timedelta(days=PREDICTION_DAYS)
        ),
        "refresh_tokens": delete(RefreshToken).where(
            or_(
                RefreshToken.expires_at < now - timedelta(days=TOKEN_DAYS),
                RefreshToken.revoked_at < now - timedelta(days=TOKEN_DAYS),
            )
        ),
    }.items():
        out[name] = int(getattr(session.execute(stmt), "rowcount", 0) or 0)
    session.commit()
    return out
