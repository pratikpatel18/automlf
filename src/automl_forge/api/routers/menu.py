"""The Menu Card: the form schema, saved presets and the plan preview (MENU_CARD.md, API.md §5)."""

import uuid
from typing import Any

from fastapi import APIRouter, Depends, Query, Request, Response
from sqlalchemy.orm import Session

from automl_forge.api.deps import current_user, get_storage
from automl_forge.api.ratelimit import PLAN_LIMIT, limiter
from automl_forge.api.schemas.presets import PresetIn, PresetOut, PresetPage
from automl_forge.common.config import Settings, get_settings
from automl_forge.common.errors import ValidationFailed
from automl_forge.core.job_config import PRESETS, JobConfig
from automl_forge.db.models import User
from automl_forge.db.session import get_session
from automl_forge.services.job_plan_service import JobPlanService
from automl_forge.services.preset_service import PresetService
from automl_forge.storage.s3 import S3Storage

router = APIRouter(tags=["menu"])


def _plans(
    session: Session = Depends(get_session),
    settings: Settings = Depends(get_settings),
    storage: S3Storage = Depends(get_storage),
) -> JobPlanService:
    return JobPlanService(session, settings, storage)


def _presets(session: Session = Depends(get_session)) -> PresetService:
    return PresetService(session)


@router.get("/options/menu")
def menu(
    dataset_id: uuid.UUID | None = None,
    target: str | None = Query(None, max_length=255),
    user: User = Depends(current_user),
    svc: JobPlanService = Depends(_plans),
) -> dict[str, Any]:
    return svc.menu(user, dataset_id, target)


@router.post("/jobs/plan")
@limiter.limit(PLAN_LIMIT)
def plan(
    request: Request,
    config: JobConfig,
    user: User = Depends(current_user),
    svc: JobPlanService = Depends(_plans),
) -> dict[str, Any]:
    result = svc.plan(user, config)
    if result["errors"]:
        raise ValidationFailed("The configuration has errors", result["errors"])
    return result


@router.get("/presets", response_model=PresetPage)
def list_presets(
    limit: int = Query(50, ge=1, le=100),
    offset: int = Query(0, ge=0),
    user: User = Depends(current_user),
    svc: PresetService = Depends(_presets),
) -> PresetPage:
    items, total = svc.list(user, limit, offset)
    return PresetPage(
        items=[PresetOut.model_validate(p) for p in items], total=total, builtin=PRESETS
    )


@router.post("/presets", status_code=201, response_model=PresetOut)
def create_preset(
    body: PresetIn, user: User = Depends(current_user), svc: PresetService = Depends(_presets)
) -> PresetOut:
    return PresetOut.model_validate(svc.create(user, body.name, body.config))


@router.get("/presets/{preset_id}", response_model=PresetOut)
def get_preset(
    preset_id: uuid.UUID, user: User = Depends(current_user), svc: PresetService = Depends(_presets)
) -> PresetOut:
    return PresetOut.model_validate(svc.get(user, preset_id))


@router.put("/presets/{preset_id}", response_model=PresetOut)
def update_preset(
    preset_id: uuid.UUID,
    body: PresetIn,
    user: User = Depends(current_user),
    svc: PresetService = Depends(_presets),
) -> PresetOut:
    return PresetOut.model_validate(svc.update(user, preset_id, body.name, body.config))


@router.delete("/presets/{preset_id}", status_code=204)
def delete_preset(
    preset_id: uuid.UUID, user: User = Depends(current_user), svc: PresetService = Depends(_presets)
) -> Response:
    svc.delete(user, preset_id)
    return Response(status_code=204)
