import shutil
import tempfile
import uuid
from pathlib import Path

from fastapi import APIRouter, Depends, File, Form, Query, Request, Response, UploadFile
from sqlalchemy.orm import Session

from automl_forge.api.deps import current_user, get_storage
from automl_forge.api.ratelimit import UPLOAD_LIMIT, limiter
from automl_forge.api.schemas.datasets import (
    DatasetDetail,
    DatasetOut,
    DatasetPage,
    Preview,
    TargetSuggestion,
)
from automl_forge.common.config import Settings, get_settings
from automl_forge.common.errors import PayloadTooLargeError, ValidationFailed
from automl_forge.db.models import User
from automl_forge.db.session import get_session
from automl_forge.services.dataset_service import DatasetService
from automl_forge.services.job_service import JobService
from automl_forge.storage.s3 import S3Storage

router = APIRouter(prefix="/datasets", tags=["datasets"])


def _service(
    session: Session = Depends(get_session),
    settings: Settings = Depends(get_settings),
    storage: S3Storage = Depends(get_storage),
) -> DatasetService:
    return DatasetService(session, settings, storage)


@router.post("", status_code=201, response_model=DatasetOut, response_model_by_alias=True)
@limiter.limit(UPLOAD_LIMIT)
def upload(
    request: Request,
    file: UploadFile = File(...),
    name: str | None = Form(None, max_length=200),
    user: User = Depends(current_user),
    svc: DatasetService = Depends(_service),
    settings: Settings = Depends(get_settings),
) -> DatasetOut:
    if not file.filename:
        raise ValidationFailed("The uploaded file has no name")
    limit = settings.max_upload_mb << 20
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / uuid.uuid4().hex  # the client's filename never touches the disk
        with path.open("wb") as out:
            shutil.copyfileobj(file.file, out, 1 << 20)
        if path.stat().st_size > limit:
            raise PayloadTooLargeError(f"The file exceeds the {settings.max_upload_mb} MB limit")
        dataset, duplicate_of = svc.upload(
            user,
            path,
            file.filename,
            name,
            request.client.host if request.client else None,
            request.headers.get("user-agent"),
        )
    return DatasetOut.model_validate(dataset).model_copy(update={"duplicate_of": duplicate_of})


@router.get("", response_model=DatasetPage, response_model_by_alias=True)
def list_datasets(
    limit: int = Query(20, ge=1, le=100),
    offset: int = Query(0, ge=0),
    user: User = Depends(current_user),
    svc: DatasetService = Depends(_service),
) -> DatasetPage:
    items, total = svc.list(user, limit, offset)
    return DatasetPage(
        items=[DatasetOut.model_validate(d) for d in items],
        total=total,
        limit=limit,
        offset=offset,
    )


@router.get("/{dataset_id}", response_model=DatasetDetail, response_model_by_alias=True)
def get_dataset(
    dataset_id: uuid.UUID,
    user: User = Depends(current_user),
    svc: DatasetService = Depends(_service),
) -> DatasetDetail:
    return DatasetDetail.model_validate(svc.get(user, dataset_id))


@router.get("/{dataset_id}/preview", response_model=Preview)
def preview(
    dataset_id: uuid.UUID,
    rows: int = Query(100, ge=1, le=500),
    user: User = Depends(current_user),
    svc: DatasetService = Depends(_service),
) -> Preview:
    return Preview(**svc.preview(user, dataset_id, rows))


@router.get("/{dataset_id}/target-suggestion", response_model=TargetSuggestion)
def target_suggestion(
    dataset_id: uuid.UUID,
    target: str = Query(..., min_length=1, max_length=200),
    user: User = Depends(current_user),
    svc: DatasetService = Depends(_service),
) -> TargetSuggestion:
    return TargetSuggestion(**svc.target_suggestion(user, dataset_id, target))


@router.delete("/{dataset_id}", status_code=204)
def delete_dataset(
    request: Request,
    dataset_id: uuid.UUID,
    user: User = Depends(current_user),
    svc: DatasetService = Depends(_service),
    session: Session = Depends(get_session),
    settings: Settings = Depends(get_settings),
    storage: S3Storage = Depends(get_storage),
) -> Response:
    ip, ua = request.client.host if request.client else None, request.headers.get("user-agent")
    svc.get(user, dataset_id)  # 404 first, before touching any job
    JobService(session, settings, storage).purge_dataset_jobs(user, dataset_id, ip, ua)
    svc.delete(user, dataset_id, ip, ua)
    return Response(status_code=204)
