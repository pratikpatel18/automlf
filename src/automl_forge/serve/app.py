"""The model server: `POST /v1/predict/{deployment_id}` with an `X-API-Key` (API.md §8)."""

import hmac
import io
import math
import time
import uuid
from datetime import UTC, datetime, timedelta
from typing import Any

import pandas as pd
from fastapi import Depends, FastAPI, Header, Request
from pydantic import BaseModel, ConfigDict, Field
from slowapi import Limiter
from slowapi.middleware import SlowAPIMiddleware
from sqlalchemy import select, update
from sqlalchemy.orm import Session

from automl_forge.api.errors import register_handlers
from automl_forge.api.middleware import (
    BodyLimitMiddleware,
    RequestIdMiddleware,
    SecurityHeadersMiddleware,
)
from automl_forge.common.config import get_settings
from automl_forge.common.errors import (
    ConflictError,
    NotFoundError,
    UnauthorizedError,
    ValidationFailed,
)
from automl_forge.common.logging import configure_logging
from automl_forge.db.models import Dataset, Deployment, Job, PredictionLog
from automl_forge.db.session import get_session
from automl_forge.serve.drift import MIN_CURRENT_ROWS, make_report
from automl_forge.serve.loader import ModelCache, predict_module
from automl_forge.services.deployment_service import hash_key, internal_key
from automl_forge.storage.s3 import S3Storage

MAX_ROWS = 1000
MAX_BODY_BYTES = 10 << 20
REFERENCE_ROWS = 2000
MAX_DRIFT_LOG_ROWS = 5000


class PredictIn(BaseModel):
    model_config = ConfigDict(extra="forbid")

    rows: list[dict[str, Any]] = Field(min_length=1, max_length=MAX_ROWS)


class DriftIn(BaseModel):
    model_config = ConfigDict(extra="forbid")

    deployment_id: uuid.UUID
    window_days: int = Field(7, ge=1, le=30)


def _limit_key(request: Request) -> str:
    key = request.headers.get("x-api-key")
    if key:
        return f"key:{hash_key(key)[:16]}"
    return f"ip:{request.client.host if request.client else '?'}"


def json_safe(value: Any) -> Any:
    """JSON columns reject NaN/Infinity, which Python's parser accepts from a client."""
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, dict):
        return {str(k): json_safe(v) for k, v in value.items()}
    if isinstance(value, list):
        return [json_safe(v) for v in value]
    return value


def check_types(rows: list[dict[str, Any]], schema: dict[str, Any]) -> None:
    """Wrong types are a 422 that names the row and column (API.md §8)."""
    text_numbers = set(schema["cleaning"]["numeric_text_columns"])
    numeric = {c["name"] for c in schema["raw_columns"] if c["type"] == "numeric"} - text_numbers
    known = {c["name"] for c in schema["raw_columns"]}
    errors = []
    for i, row in enumerate(rows):
        for name, value in row.items():
            if name not in known or value is None:
                continue  # unknown columns are ignored
            if isinstance(value, (dict, list)) or (
                name in numeric and (isinstance(value, (str, bool)))
            ):
                kind = "a number" if name in numeric else "a single value"
                errors.append({"row": i, "field": name, "message": f"expected {kind}"})
        if len(errors) >= 20:
            break
    if errors:
        raise ValidationFailed(f"{len(errors)} value(s) have the wrong type", errors)


def create_app() -> FastAPI:
    settings = get_settings()
    configure_logging()
    prod = settings.app_env == "prod"
    app = FastAPI(
        title="AutoML Forge model server",
        docs_url=None if prod else "/docs",
        redoc_url=None if prod else "/redoc",
        openapi_url=None if prod else "/openapi.json",
    )
    app.state.limiter = Limiter(key_func=_limit_key, default_limits=["600/minute"])
    app.add_middleware(BodyLimitMiddleware, max_bytes=lambda: MAX_BODY_BYTES)
    app.add_middleware(SlowAPIMiddleware)
    app.add_middleware(RequestIdMiddleware)
    app.add_middleware(SecurityHeadersMiddleware, hsts=prod)
    register_handlers(app)
    storage = S3Storage(settings)
    cache = ModelCache(settings, storage)

    def authenticate(session: Session, deployment_id: uuid.UUID, key: str | None) -> Deployment:
        dep = session.get(Deployment, deployment_id)
        # one answer for unknown id, wrong key, paused and deleted: nothing to enumerate
        ok = (
            dep is not None
            and dep.status == "active"
            and key is not None
            and hmac.compare_digest(hash_key(key), dep.api_key_hash)
        )
        if not ok or dep is None:
            raise UnauthorizedError("Invalid or missing API key")
        return dep

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.post("/v1/predict/{deployment_id}")
    def predict(
        deployment_id: uuid.UUID,
        body: PredictIn,
        x_api_key: str | None = Header(None),
        session: Session = Depends(get_session),
    ) -> dict[str, Any]:
        dep = authenticate(session, deployment_id, x_api_key)
        started = time.perf_counter()
        loaded = cache.get(dep, session)
        check_types(body.rows, loaded.schema)
        out, notes = predict_module().predict_frame(
            pd.DataFrame(body.rows), loaded.model, loaded.schema
        )
        classes = loaded.schema.get("classes")
        predictions = []
        for i in range(len(out)):
            value = out["prediction"].iloc[i]
            if classes:
                predictions.append({
                    "label": value,
                    "probabilities": {
                        str(c): float(out[f"proba_{c}"].iloc[i])
                        for c in classes if f"proba_{c}" in out
                    },
                })  # fmt: skip
            else:
                predictions.append({"value": float(value)})
        missing = [n for n in notes if "is missing" in n]
        warnings = [f"{len(missing)} missing columns filled as NaN"] if missing else []
        warnings += [n for n in notes if n not in missing]
        latency = round((time.perf_counter() - started) * 1000, 1)
        session.add_all(
            PredictionLog(
                deployment_id=dep.id,
                features=json_safe(row),
                prediction=json_safe(pred),
                latency_ms=latency,
            )
            for row, pred in zip(body.rows, predictions, strict=True)
        )
        session.execute(
            update(Deployment).where(Deployment.id == dep.id)
            .values(request_count=Deployment.request_count + 1)
        )  # fmt: skip
        session.commit()
        return {"predictions": json_safe(predictions), "model_uri": loaded.model_uri,
                "latency_ms": latency, "warnings": warnings}  # fmt: skip

    @app.post("/internal/drift")
    def drift(
        body: DriftIn,
        x_internal_key: str | None = Header(None),
        session: Session = Depends(get_session),
    ) -> dict[str, Any]:
        """Called by the API after it checked who owns the deployment (never by a client)."""
        wanted = internal_key(settings)
        if x_internal_key is None or not hmac.compare_digest(x_internal_key, wanted):
            raise UnauthorizedError("Invalid internal key")
        dep = session.get(Deployment, body.deployment_id)
        if dep is None or dep.status == "deleted":
            raise NotFoundError("Deployment not found")
        since = datetime.now(UTC) - timedelta(days=body.window_days)
        logs = session.scalars(
            select(PredictionLog.features)
            .where(PredictionLog.deployment_id == dep.id, PredictionLog.created_at >= since)
            .order_by(PredictionLog.created_at.desc())
            .limit(MAX_DRIFT_LOG_ROWS)
        ).all()
        if len(logs) < MIN_CURRENT_ROWS:
            raise ConflictError(
                f"Only {len(logs)} predictions in the last {body.window_days} days; "
                f"at least {MIN_CURRENT_ROWS} are needed for a drift report"
            )
        loaded = cache.get(dep, session)
        reference = _reference(session, storage, settings, dep)
        summary, html = make_report(reference, pd.DataFrame(list(logs)), loaded.schema)
        key = f"{dep.owner_id}/{dep.job_id}/deployments/{dep.id}/drift.html"
        storage.upload(settings.s3_bucket_artifacts, key, html.encode(), "text/html")
        return {**summary, "window_days": body.window_days, "report_key": key}

    return app


def _reference(
    session: Session, storage: S3Storage, settings: Any, dep: Deployment
) -> pd.DataFrame:
    job = session.get(Job, dep.job_id)
    ds = session.get(Dataset, job.dataset_id) if job else None
    if ds is None or ds.status == "deleted" or not ds.parquet_key:
        raise ConflictError("The training data of this deployment is no longer available")
    frame = pd.read_parquet(
        io.BytesIO(storage.download(settings.s3_bucket_datasets, ds.parquet_key))
    )
    return frame.sample(min(len(frame), REFERENCE_ROWS), random_state=0)


app = create_app()
