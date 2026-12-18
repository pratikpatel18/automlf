from datetime import datetime
from typing import Any
from uuid import UUID

from pydantic import BaseModel, ConfigDict


class JobOut(BaseModel):
    id: UUID
    dataset_id: UUID
    name: str
    preset: str
    target: str
    task_type: str
    metric: str
    status: str
    best_score: float | None
    warnings: list[Any]
    error: str | None
    queued_at: datetime
    started_at: datetime | None
    finished_at: datetime | None
    duration_seconds: float | None

    model_config = ConfigDict(from_attributes=True)


class JobDetail(JobOut):
    config: dict[str, Any]
    resolved_plan: dict[str, Any] | None
    prefect_flow_run_id: UUID | None


class JobPage(BaseModel):
    items: list[JobOut]
    total: int
    limit: int
    offset: int


class JobQueued(BaseModel):
    id: UUID
    status: str
    preset: str
    prefect_flow_run_id: UUID | None
    warnings: list[Any]
    queued_at: datetime

    model_config = ConfigDict(from_attributes=True)


class StageOut(BaseModel):
    stage: str
    status: str
    progress: float | None = None
    message: str | None = None
    duration_seconds: float | None = None


class ModelStatus(BaseModel):
    algorithm_key: str
    status: str
    trials_done: int
    cv_mean: float | None = None
    best_cv_so_far: float | None = None


class JobStatusOut(BaseModel):
    id: UUID
    status: str
    elapsed_seconds: float
    stages: list[StageOut]
    models: list[ModelStatus]


class Presigned(BaseModel):
    url: str
    expires_at: datetime


class DownloadOut(Presigned):
    sha256: str
    size_bytes: int


class ArtifactOut(BaseModel):
    id: UUID
    kind: str
    name: str
    size_bytes: int | None
    sha256: str | None
    created_at: datetime

    model_config = ConfigDict(from_attributes=True)
