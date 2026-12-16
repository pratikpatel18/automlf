from collections.abc import Callable

import httpx
import structlog
from fastapi import APIRouter
from fastapi.responses import JSONResponse
from sqlalchemy import text

from automl_forge import __version__
from automl_forge.common.config import get_settings
from automl_forge.db.session import get_engine
from automl_forge.storage.s3 import S3Storage

router = APIRouter()
log = structlog.get_logger()


@router.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok", "version": __version__}


def _database() -> None:
    with get_engine().connect() as conn:
        conn.execute(text("select 1"))


def _minio() -> None:
    S3Storage().check_bucket(get_settings().s3_bucket_datasets)


def _http(url: str) -> Callable[[], None]:
    def check() -> None:
        httpx.get(url, timeout=3).raise_for_status()

    return check


def run_checks() -> list[str]:
    """Names of failing dependencies."""
    s = get_settings()
    checks = {
        "database": _database,
        "minio": _minio,
        "prefect": _http(s.prefect_api_url.rstrip("/") + "/health"),
        "mlflow": _http(s.mlflow_tracking_uri.rstrip("/") + "/health"),
    }
    failing = []
    for name, check in checks.items():
        try:
            check()
        except Exception as exc:
            log.warning("dependency_down", dependency=name, error=str(exc))
            failing.append(name)
    return failing


@router.get("/ready")
def ready() -> JSONResponse:
    failing = run_checks()
    if failing:
        return JSONResponse({"status": "not_ready", "failing": failing}, status_code=503)
    return JSONResponse({"status": "ready"})
