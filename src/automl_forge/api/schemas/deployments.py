import uuid
from datetime import datetime
from typing import Any

from pydantic import BaseModel


class DeploymentOut(BaseModel):
    id: uuid.UUID
    job_id: uuid.UUID
    status: str
    api_key_prefix: str
    request_count: int
    model_uri: str
    endpoint: str
    created_at: datetime


class DeploymentPage(BaseModel):
    items: list[DeploymentOut]
    total: int
    limit: int
    offset: int


class DeployOut(BaseModel):
    deployment_id: uuid.UUID
    endpoint: str
    api_key: str  # shown once; only its hash is stored


class KeyOut(BaseModel):
    api_key: str


class DriftOut(BaseModel):
    window_days: int
    n_reference: int
    n_current: int
    dataset_drift: bool
    share_drifted: float
    drifted_columns: list[str]
    columns: dict[str, Any]
    report_url: str
