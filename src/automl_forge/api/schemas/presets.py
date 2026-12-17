from datetime import datetime
from typing import Any
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field


class PresetIn(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str = Field(min_length=1, max_length=100)
    config: dict[str, Any]  # a partial JobConfig without dataset_id, target and name


class PresetOut(BaseModel):
    id: UUID
    name: str
    config: dict[str, Any]
    created_at: datetime
    updated_at: datetime

    model_config = ConfigDict(from_attributes=True)


class PresetPage(BaseModel):
    items: list[PresetOut]
    total: int
    builtin: dict[str, Any]  # quick / balanced / thorough: what each changes
