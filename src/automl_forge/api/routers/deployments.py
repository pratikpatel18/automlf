"""Deployments (API.md §8). Prediction itself is served by `automl_forge.serve` on :8100."""

import uuid
from typing import Any

import httpx
from fastapi import APIRouter, Depends, Query, Request, Response
from sqlalchemy.orm import Session

from automl_forge.api.deps import current_user, get_storage
from automl_forge.api.schemas.deployments import (
    DeploymentOut,
    DeploymentPage,
    DeployOut,
    DriftOut,
    KeyOut,
)
from automl_forge.common.config import Settings, get_settings
from automl_forge.common.errors import AppError, ConflictError, ServiceUnavailableError
from automl_forge.db.models import User
from automl_forge.db.session import get_session
from automl_forge.services.deployment_service import (
    DeploymentService,
    internal_key,
    public_view,
)
from automl_forge.storage.s3 import S3Storage

router = APIRouter(tags=["deployments"])


def _svc(
    session: Session = Depends(get_session), settings: Settings = Depends(get_settings)
) -> DeploymentService:
    return DeploymentService(session, settings)


def _ctx(request: Request) -> tuple[str | None, str | None]:
    return (request.client.host if request.client else None), request.headers.get("user-agent")


@router.post("/jobs/{job_id}/deploy", status_code=201, response_model=DeployOut)
def deploy(
    request: Request,
    job_id: uuid.UUID,
    user: User = Depends(current_user),
    svc: DeploymentService = Depends(_svc),
    settings: Settings = Depends(get_settings),
) -> dict[str, Any]:
    dep, key = svc.deploy(user, job_id, *_ctx(request))
    endpoint = public_view(dep, settings)["endpoint"]
    return {"deployment_id": dep.id, "api_key": key, "endpoint": endpoint}


@router.get("/deployments", response_model=DeploymentPage)
def list_deployments(
    limit: int = Query(20, ge=1, le=100),
    offset: int = Query(0, ge=0),
    user: User = Depends(current_user),
    svc: DeploymentService = Depends(_svc),
    settings: Settings = Depends(get_settings),
) -> dict[str, Any]:
    rows, total = svc.list(user, limit, offset)
    items = [public_view(d, settings) for d in rows]
    return {"items": items, "total": total, "limit": limit, "offset": offset}


@router.get("/deployments/{deployment_id}", response_model=DeploymentOut)
def get_deployment(
    deployment_id: uuid.UUID,
    user: User = Depends(current_user),
    svc: DeploymentService = Depends(_svc),
    settings: Settings = Depends(get_settings),
) -> dict[str, Any]:
    return public_view(svc.get(user, deployment_id), settings)


@router.post("/deployments/{deployment_id}/pause", response_model=DeploymentOut)
def pause(
    deployment_id: uuid.UUID,
    user: User = Depends(current_user),
    svc: DeploymentService = Depends(_svc),
    settings: Settings = Depends(get_settings),
) -> dict[str, Any]:
    return public_view(svc.set_status(user, deployment_id, "paused"), settings)


@router.post("/deployments/{deployment_id}/resume", response_model=DeploymentOut)
def resume(
    deployment_id: uuid.UUID,
    user: User = Depends(current_user),
    svc: DeploymentService = Depends(_svc),
    settings: Settings = Depends(get_settings),
) -> dict[str, Any]:
    return public_view(svc.set_status(user, deployment_id, "active"), settings)


@router.post("/deployments/{deployment_id}/rotate-key", response_model=KeyOut)
def rotate_key(
    request: Request,
    deployment_id: uuid.UUID,
    user: User = Depends(current_user),
    svc: DeploymentService = Depends(_svc),
) -> dict[str, str]:
    return {"api_key": svc.rotate_key(user, deployment_id, *_ctx(request))[1]}


@router.delete("/deployments/{deployment_id}", status_code=204)
def delete_deployment(
    deployment_id: uuid.UUID,
    user: User = Depends(current_user),
    svc: DeploymentService = Depends(_svc),
) -> Response:
    svc.delete(user, deployment_id)
    return Response(status_code=204)


@router.get("/deployments/{deployment_id}/drift", response_model=DriftOut)
def drift(
    deployment_id: uuid.UUID,
    window_days: int = Query(7, ge=1, le=30),
    user: User = Depends(current_user),
    svc: DeploymentService = Depends(_svc),
    settings: Settings = Depends(get_settings),
    storage: S3Storage = Depends(get_storage),
) -> dict[str, Any]:
    dep = svc.get(user, deployment_id)  # ownership first: only then is the server asked
    try:
        r = httpx.post(
            f"{settings.serve_url}/internal/drift",
            json={"deployment_id": str(dep.id), "window_days": window_days},
            headers={"X-Internal-Key": internal_key(settings)},
            timeout=180,
        )
    except httpx.HTTPError as exc:
        raise ServiceUnavailableError("The model server is not reachable") from exc
    if r.status_code == 409:
        raise ConflictError(r.json().get("detail", "Not enough data for a drift report"))
    if r.status_code != 200:
        raise AppError("The drift report could not be made")
    body = r.json()
    url = storage.presign(settings.s3_bucket_artifacts, body.pop("report_key"))
    return {**body, "report_url": url}
