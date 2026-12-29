"""Retention and physical deletion (DATABASE.md §6, SECURITYCHECK S-PRIV-1/3).

Dataset delete is soft; this removes the stored objects and rows later. Everything here is
idempotent: running it twice, or after a crash, does no harm."""

from datetime import UTC, datetime, timedelta

import structlog
from mlflow import MlflowClient
from sqlalchemy import delete, or_, select
from sqlalchemy.orm import Session

from automl_forge.common.config import Settings
from automl_forge.common.enums import JOB_TERMINAL, JobStatus
from automl_forge.db.models import AuditEvent, Dataset, Job, PredictionLog, RefreshToken
from automl_forge.services.audit import record_event
from automl_forge.services.job_service import fail_dead_jobs
from automl_forge.storage.s3 import S3Storage
from automl_forge.tracking.mlflow_client import reachable

log = structlog.get_logger()
AUDIT_DAYS, PREDICTION_DAYS, TOKEN_DAYS = 180, 30, 7


def _remove(storage: S3Storage, bucket: str, folder: str) -> bool:
    try:
        storage.delete_folder(bucket, folder)
        return True
    except Exception as exc:  # keep the row so the next run retries, never lose track of data
        log.warning("cleanup_object_failed", bucket=bucket, key=folder, error=str(exc))
        return False


def purge_deleted_datasets(session: Session, settings: Settings, storage: S3Storage) -> int:
    """Removes soft-deleted datasets with their jobs, artifacts and exports. A dataset whose jobs
    are still running waits for the next run."""
    fail_dead_jobs(session)  # a job nobody works on would keep its dataset for ever
    purged = 0
    for ds in session.scalars(select(Dataset).where(Dataset.status == "deleted")).all():
        jobs = session.scalars(select(Job).where(Job.dataset_id == ds.id)).all()
        if any(JobStatus(j.status) not in JOB_TERMINAL for j in jobs):
            continue
        ok = _remove(storage, settings.s3_bucket_datasets, f"{ds.owner_id}/{ds.id}")
        for job in jobs:
            for bucket in (settings.s3_bucket_artifacts, settings.s3_bucket_exports):
                ok &= _remove(storage, bucket, f"{job.owner_id}/{job.id}")
        if ok:
            for job in jobs:  # `purge_mlflow` goes by these
                record_event(session, ds.owner_id, "job_delete", details={"job_id": str(job.id)})
            session.delete(ds)  # jobs, stages, runs and artifact rows cascade
            purged += 1
    session.commit()
    return purged


def purge_mlflow(session: Session, settings: Settings, storage: S3Storage) -> int:
    """Removes MLflow's copy (model files, registered model, experiment) of every deleted job.
    It follows the recorded deletions, not "jobs that are not in this database": while a backup is
    being restored that would be every job."""
    if not reachable(settings.mlflow_tracking_uri):
        log.warning("cleanup_mlflow_unreachable", uri=settings.mlflow_tracking_uri)
        return 0
    client = MlflowClient(settings.mlflow_tracking_uri)
    job_id = AuditEvent.details["job_id"].as_string()
    purged = 0
    for deleted in session.scalars(select(job_id).where(AuditEvent.event == "job_delete")).all():
        try:
            exp = client.get_experiment_by_name(f"job-{deleted}")
            if exp is None or exp.lifecycle_stage == "deleted":
                continue
            storage.delete_folder(settings.s3_bucket_mlflow, exp.experiment_id)
            for model in client.search_registered_models(f"name='job-{deleted}-best'"):
                client.delete_registered_model(model.name)
            client.delete_experiment(exp.experiment_id)  # last: until then the next run retries
            purged += 1
        except Exception as exc:
            log.warning("cleanup_mlflow_failed", job_id=deleted, error=str(exc))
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
