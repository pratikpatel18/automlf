"""Starts a run of the deployed flow for one job (used by `POST /jobs`, Phase 19)."""

from __future__ import annotations

import uuid
from typing import Any, cast

from prefect.deployments import run_deployment
from sqlalchemy import update
from sqlalchemy.orm import Session

from automl_forge.db.models import Job
from automl_forge.orchestration.deploy import DEPLOYMENT


def submit(session: Session, job_id: uuid.UUID) -> uuid.UUID:
    """Queue a flow run and store its id on the job. The job stays `queued` until the worker
    starts it. `timeout=0` returns at once instead of waiting for the run to finish."""
    run = cast(
        Any,
        run_deployment(f"automl-flow/{DEPLOYMENT}", parameters={"job_id": str(job_id)}, timeout=0),
    )
    session.execute(update(Job).where(Job.id == job_id).values(prefect_flow_run_id=run.id))
    return uuid.UUID(str(run.id))
