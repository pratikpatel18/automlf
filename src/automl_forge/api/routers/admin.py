"""Admin routes (API.md §9). Every route needs role=admin (S-AZ-2): 401 without token, 403 users."""

import uuid
from typing import Any

from fastapi import APIRouter, Depends, Query, Request
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from automl_forge.api.deps import admin_user
from automl_forge.api.schemas.admin import AdminStats, AdminUser, AdminUserPage, UserPatch
from automl_forge.api.schemas.jobs import JobOut, JobPage
from automl_forge.common.errors import ConflictError, NotFoundError
from automl_forge.db.models import Dataset, Export, Job, User
from automl_forge.db.session import get_session
from automl_forge.services.audit import record_event
from automl_forge.services.job_service import fail_dead_jobs

router = APIRouter(prefix="/admin", tags=["admin"], dependencies=[Depends(admin_user)])


@router.get("/users", response_model=AdminUserPage)
def list_users(
    limit: int = Query(20, ge=1, le=100),
    offset: int = Query(0, ge=0),
    session: Session = Depends(get_session),
) -> dict[str, Any]:
    total = session.scalar(select(func.count()).select_from(User)) or 0
    rows = session.scalars(select(User).order_by(User.created_at).limit(limit).offset(offset))
    return {"items": list(rows), "total": total, "limit": limit, "offset": offset}


@router.patch("/users/{user_id}", response_model=AdminUser)
def patch_user(
    request: Request,
    user_id: uuid.UUID,
    body: UserPatch,
    admin: User = Depends(admin_user),
    session: Session = Depends(get_session),
) -> User:
    user = session.get(User, user_id)
    if user is None:
        raise NotFoundError("User not found")
    if user.id == admin.id and (body.is_active is False or body.role == "user"):
        raise ConflictError("You cannot deactivate or demote yourself")  # no admin lock-out
    changes = body.model_dump(exclude_none=True)
    for key, value in changes.items():
        setattr(user, key, value)
    record_event(
        session, admin.id, "admin_user_update",
        request.client.host if request.client else None, request.headers.get("user-agent"),
        {"target": str(user.id), **changes},
    )  # fmt: skip
    session.commit()
    return user


@router.get("/jobs", response_model=JobPage)
def list_jobs(
    status: str | None = None,
    limit: int = Query(20, ge=1, le=100),
    offset: int = Query(0, ge=0),
    session: Session = Depends(get_session),
) -> dict[str, Any]:
    fail_dead_jobs(session)
    query = select(Job)
    if status:
        query = query.where(Job.status == status)
    total = session.scalar(select(func.count()).select_from(query.subquery())) or 0
    rows = session.scalars(query.order_by(Job.queued_at.desc()).limit(limit).offset(offset))
    return {
        "items": [JobOut.model_validate(j) for j in rows],
        "total": total, "limit": limit, "offset": offset,
    }  # fmt: skip


@router.get("/stats", response_model=AdminStats)
def stats(session: Session = Depends(get_session)) -> dict[str, Any]:
    fail_dead_jobs(session)
    by_status = {
        str(k): int(n)
        for k, n in session.execute(select(Job.status, func.count()).group_by(Job.status))
    }
    stored = (session.scalar(select(func.coalesce(func.sum(Dataset.size_bytes), 0))) or 0) + (
        session.scalar(select(func.coalesce(func.sum(Export.size_bytes), 0))) or 0
    )
    return {
        "users": session.scalar(select(func.count()).select_from(User)) or 0,
        "active_users": session.scalar(select(func.count()).where(User.is_active)) or 0,
        "datasets": session.scalar(select(func.count()).select_from(Dataset)) or 0,
        "jobs_by_status": by_status,
        "storage_bytes": int(stored),
        "avg_job_seconds": session.scalar(select(func.avg(Job.duration_seconds))),
    }
