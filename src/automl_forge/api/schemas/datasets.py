import uuid
from datetime import datetime
from typing import Any

from pydantic import BaseModel, ConfigDict, Field


class DatasetOut(BaseModel):
    model_config = ConfigDict(from_attributes=True, populate_by_name=True)

    id: uuid.UUID
    name: str
    file_format: str
    n_rows: int | None
    n_cols: int | None
    size_bytes: int
    status: str
    schema_: list[dict[str, Any]] | None = Field(default=None, alias="schema")
    duplicate_of: uuid.UUID | None = None
    created_at: datetime


class DatasetDetail(DatasetOut):
    original_filename: str
    profile_summary: dict[str, Any] | None = None


class DatasetPage(BaseModel):
    items: list[DatasetOut]
    total: int
    limit: int
    offset: int


class Preview(BaseModel):
    columns: list[str]
    rows: list[list[Any]]


class TargetSuggestion(BaseModel):
    task_type: str
    n_classes: int | None
    class_balance: dict[str, float] | None
    imbalance_ratio: float | None
    target_min: float | None
    n_missing: int
    warnings: list[dict[str, Any]]
