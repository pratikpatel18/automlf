"""Jobs, results and the ZIP download (API.md §5-7)."""

import uuid
from typing import Any, Literal

from fastapi import APIRouter, Depends, Query, Request, Response
from sqlalchemy.orm import Session

from automl_forge.api.deps import current_user, get_storage
from automl_forge.api.ratelimit import JOB_LIMIT, limiter
from automl_forge.api.schemas.jobs import (
    ArtifactOut,
    DownloadOut,
    JobDetail,
    JobPage,
    JobQueued,
    JobStatusOut,
    Presigned,
)
from automl_forge.common.config import Settings, get_settings
from automl_forge.core.job_config import JobConfig
from automl_forge.db.models import User
from automl_forge.db.session import get_session
from automl_forge.services.job_service import JobService
from automl_forge.services.result_service import ResultService
from automl_forge.storage.s3 import S3Storage

router = APIRouter(prefix="/jobs", tags=["jobs"])
JobStatusName = Literal["queued", "running", "succeeded", "partial_success", "failed", "cancelled"]


def _ctx(request: Request) -> tuple[str | None, str | None]:
    return (request.client.host if request.client else None), request.headers.get("user-agent")


def _jobs(
    session: Session = Depends(get_session),
    settings: Settings = Depends(get_settings),
    storage: S3Storage = Depends(get_storage),
) -> JobService:
    return JobService(session, settings, storage)


def _results(
    session: Session = Depends(get_session),
    settings: Settings = Depends(get_settings),
    storage: S3Storage = Depends(get_storage),
) -> ResultService:
    return ResultService(session, settings, storage)


@router.post("", status_code=202, response_model=JobQueued)
@limiter.limit(JOB_LIMIT)
def create_job(
    request: Request,
    config: JobConfig,
    user: User = Depends(current_user),
    svc: JobService = Depends(_jobs),
) -> JobQueued:
    return JobQueued.model_validate(svc.create(user, config, *_ctx(request)))


@router.get("", response_model=JobPage)
def list_jobs(
    status: JobStatusName | None = None,
    dataset_id: uuid.UUID | None = None,
    limit: int = Query(20, ge=1, le=100),
    offset: int = Query(0, ge=0),
    user: User = Depends(current_user),
    svc: JobService = Depends(_jobs),
) -> dict[str, Any]:
    items, total = svc.list_jobs(user, limit, offset, status, dataset_id)
    return {"items": items, "total": total, "limit": limit, "offset": offset}


@router.get("/{job_id}", response_model=JobDetail)
def get_job(
    job_id: uuid.UUID, user: User = Depends(current_user), svc: JobService = Depends(_jobs)
) -> Any:
    return svc.get(user, job_id)


@router.get("/{job_id}/status", response_model=JobStatusOut)
def job_status(
    job_id: uuid.UUID, user: User = Depends(current_user), svc: JobService = Depends(_jobs)
) -> dict[str, Any]:
    return svc.status(user, job_id)


@router.post("/{job_id}/cancel", status_code=202, response_model=JobStatusOut)
def cancel(
    request: Request,
    job_id: uuid.UUID,
    user: User = Depends(current_user),
    svc: JobService = Depends(_jobs),
) -> dict[str, Any]:
    svc.cancel(user, job_id, *_ctx(request))
    return svc.status(user, job_id)


@router.post("/{job_id}/rerun", status_code=202, response_model=JobQueued)
@limiter.limit(JOB_LIMIT)
def rerun(
    request: Request,
    job_id: uuid.UUID,
    user: User = Depends(current_user),
    svc: JobService = Depends(_jobs),
) -> JobQueued:
    return JobQueued.model_validate(svc.rerun(user, job_id, *_ctx(request)))


@router.delete("/{job_id}", status_code=204)
def delete_job(
    request: Request,
    job_id: uuid.UUID,
    user: User = Depends(current_user),
    svc: JobService = Depends(_jobs),
) -> Response:
    svc.delete(user, job_id, *_ctx(request))
    return Response(status_code=204)


# --- results ------------------------------------------------------------------------------------
@router.get("/{job_id}/profile")
def profile(
    job_id: uuid.UUID, user: User = Depends(current_user), svc: ResultService = Depends(_results)
) -> Any:
    return svc.profile(user, job_id)


@router.get("/{job_id}/eda")
def eda(
    job_id: uuid.UUID, user: User = Depends(current_user), svc: ResultService = Depends(_results)
) -> Any:
    return svc.eda(user, job_id)


@router.get("/{job_id}/cleaning-log")
def cleaning_log(
    job_id: uuid.UUID, user: User = Depends(current_user), svc: ResultService = Depends(_results)
) -> Any:
    return svc.cleaning_log(user, job_id)


@router.get("/{job_id}/plan")
def plan(
    job_id: uuid.UUID, user: User = Depends(current_user), svc: ResultService = Depends(_results)
) -> Any:
    return svc.plan(user, job_id)


@router.get("/{job_id}/leaderboard")
def leaderboard(
    job_id: uuid.UUID, user: User = Depends(current_user), svc: ResultService = Depends(_results)
) -> Any:
    return svc.leaderboard(user, job_id)


@router.get("/{job_id}/evaluation/{algorithm_key}")
def evaluation(
    job_id: uuid.UUID,
    algorithm_key: str,
    user: User = Depends(current_user),
    svc: ResultService = Depends(_results),
) -> Any:
    return svc.evaluation(user, job_id, algorithm_key)


@router.get("/{job_id}/explainability")
def explainability(
    job_id: uuid.UUID,
    algorithm_key: str | None = Query(None, max_length=64),
    user: User = Depends(current_user),
    svc: ResultService = Depends(_results),
) -> Any:
    return svc.explainability(user, job_id, algorithm_key)


@router.get("/{job_id}/report", response_model=Presigned)
def report(
    job_id: uuid.UUID,
    format: Literal["pdf", "html"] = "html",
    user: User = Depends(current_user),
    svc: ResultService = Depends(_results),
) -> Any:
    return svc.report(user, job_id, format)


@router.get("/{job_id}/artifacts", response_model=list[ArtifactOut])
def artifacts(
    job_id: uuid.UUID, user: User = Depends(current_user), svc: ResultService = Depends(_results)
) -> Any:
    return svc.artifacts(user, job_id)


@router.get("/{job_id}/download", response_model=DownloadOut)
def download(
    request: Request,
    job_id: uuid.UUID,
    user: User = Depends(current_user),
    svc: ResultService = Depends(_results),
) -> Any:
    return svc.download(user, job_id, *_ctx(request))
