"""Deployments: one API key per deployed model (API.md §8, SECURITYCHECK S-AZ-4)."""

import hashlib
import secrets
import uuid
from typing import Any

import structlog
from mlflow import MlflowClient
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from automl_forge.common.config import Settings
from automl_forge.common.enums import JobStatus
from automl_forge.common.errors import ConflictError, NotFoundError
from automl_forge.db.models import Deployment, Export, Job, User
from automl_forge.services.audit import record_event

log = structlog.get_logger()
KEY_PREFIX = "amf_"
LIVE = ("active", "paused")


def new_api_key() -> tuple[str, str, str]:
    """(the key to show once, its SHA-256 for the database, the 12-char display prefix)."""
    raw = KEY_PREFIX + secrets.token_urlsafe(32)  # 32 random bytes
    return raw, hash_key(raw), raw[:12]


def hash_key(raw: str) -> str:
    return hashlib.sha256(raw.encode()).hexdigest()


def internal_key(settings: Settings) -> str:
    """Shared by the API and the model server for the calls only they make to each other."""
    return hashlib.sha256(f"serve-internal:{settings.secret_key}".encode()).hexdigest()


def model_uri(job_id: uuid.UUID) -> str:
    return f"models:/job-{job_id}-best@champion"


class DeploymentService:
    def __init__(self, session: Session, settings: Settings):
        self.session, self.settings = session, settings

    def get(self, owner: User, deployment_id: uuid.UUID) -> Deployment:
        dep = self.session.scalar(
            select(Deployment).where(
                Deployment.id == deployment_id,
                Deployment.owner_id == owner.id,
                Deployment.status.in_(LIVE),
            )
        )
        if dep is None:
            raise NotFoundError("Deployment not found")
        return dep

    def list(self, owner: User, limit: int, offset: int) -> tuple[list[Deployment], int]:
        where = (Deployment.owner_id == owner.id, Deployment.status.in_(LIVE))
        total = self.session.scalar(select(func.count()).select_from(Deployment).where(*where))
        rows = self.session.scalars(
            select(Deployment)
            .where(*where)
            .order_by(Deployment.created_at.desc())
            .limit(limit)
            .offset(offset)
        )
        return list(rows), int(total or 0)

    def deploy(
        self, owner: User, job_id: uuid.UUID, ip: str | None, ua: str | None
    ) -> tuple[Deployment, str]:
        job = self.session.scalar(select(Job).where(Job.id == job_id, Job.owner_id == owner.id))
        if job is None:
            raise NotFoundError("Job not found")
        if JobStatus(job.status) not in (JobStatus.SUCCEEDED, JobStatus.PARTIAL_SUCCESS):
            raise ConflictError("Only a finished job with a model can be deployed")
        if job.best_model_run_id is None or self.session.get(Export, job.id) is None:
            raise ConflictError("This job has no exported model to deploy")
        live = self.session.scalar(
            select(func.count())
            .select_from(Deployment)
            .where(Deployment.owner_id == owner.id, Deployment.status.in_(LIVE))
        )
        if (live or 0) >= self.settings.max_deployments_per_user:
            cap = self.settings.max_deployments_per_user
            raise ConflictError(f"You can have at most {cap} deployments")
        uri = model_uri(job.id)
        self._check_registered(job.id)
        raw, digest, prefix = new_api_key()
        dep = Deployment(
            owner_id=owner.id, job_id=job.id, model_run_id=job.best_model_run_id,
            mlflow_model_uri=uri, api_key_hash=digest, api_key_prefix=prefix,
        )  # fmt: skip
        self.session.add(dep)
        self.session.flush()
        record_event(self.session, owner.id, "deploy_create", ip, ua,
                     {"deployment_id": str(dep.id), "job_id": str(job.id)})  # fmt: skip
        self.session.commit()
        return dep, raw

    def _check_registered(self, job_id: uuid.UUID) -> None:
        try:
            MlflowClient(self.settings.mlflow_tracking_uri).get_model_version_by_alias(
                f"job-{job_id}-best", "champion"
            )
        except Exception as exc:
            log.warning("deploy_model_not_registered", job_id=str(job_id), error=str(exc))
            raise ConflictError("The model of this job is not in the model registry") from exc

    def set_status(self, owner: User, deployment_id: uuid.UUID, status: str) -> Deployment:
        dep = self.get(owner, deployment_id)
        dep.status = status
        self.session.commit()
        return dep

    def rotate_key(
        self, owner: User, deployment_id: uuid.UUID, ip: str | None, ua: str | None
    ) -> tuple[Deployment, str]:
        dep = self.get(owner, deployment_id)
        raw, dep.api_key_hash, dep.api_key_prefix = new_api_key()
        record_event(self.session, owner.id, "api_key_rotate", ip, ua,
                     {"deployment_id": str(dep.id)})  # fmt: skip
        self.session.commit()
        return dep, raw

    def delete(self, owner: User, deployment_id: uuid.UUID) -> None:
        self.get(owner, deployment_id).status = "deleted"  # the key stops working at once
        self.session.commit()


def public_view(dep: Deployment, settings: Settings) -> dict[str, Any]:
    return {
        "id": dep.id, "job_id": dep.job_id, "status": dep.status,
        "api_key_prefix": dep.api_key_prefix, "request_count": dep.request_count,
        "model_uri": dep.mlflow_model_uri, "created_at": dep.created_at,
        "endpoint": f"{settings.serve_public_url}/v1/predict/{dep.id}",
    }  # fmt: skip
