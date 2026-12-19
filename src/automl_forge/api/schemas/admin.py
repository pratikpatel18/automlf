import uuid
from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict


class AdminUser(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    email: str
    full_name: str | None
    role: str
    is_active: bool
    locked_until: datetime | None
    created_at: datetime


class AdminUserPage(BaseModel):
    items: list[AdminUser]
    total: int
    limit: int
    offset: int


class UserPatch(BaseModel):
    model_config = ConfigDict(extra="forbid")

    is_active: bool | None = None
    role: Literal["user", "admin"] | None = None


class AdminStats(BaseModel):
    users: int
    active_users: int
    datasets: int
    jobs_by_status: dict[str, int]
    storage_bytes: int
    avg_job_seconds: float | None
