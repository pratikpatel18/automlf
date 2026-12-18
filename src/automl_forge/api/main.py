from fastapi import FastAPI

from automl_forge.api.errors import register_handlers
from automl_forge.api.middleware import BodyLimitMiddleware, RequestIdMiddleware
from automl_forge.api.ratelimit import limiter
from automl_forge.api.routers import auth, catalog, datasets, health, jobs, menu
from automl_forge.common.config import get_settings
from automl_forge.common.logging import configure_logging


def create_app() -> FastAPI:
    settings = get_settings()
    configure_logging()
    prod = settings.app_env == "prod"
    app = FastAPI(
        title="AutoML Forge",
        docs_url=None if prod else "/docs",
        redoc_url=None if prod else "/redoc",
        openapi_url=None if prod else "/openapi.json",
    )
    app.state.limiter = limiter
    # +1 MiB of multipart overhead; the exact file-size check happens in the upload route
    app.add_middleware(
        BodyLimitMiddleware, max_bytes=lambda: (get_settings().max_upload_mb + 1) << 20
    )
    app.add_middleware(RequestIdMiddleware)
    register_handlers(app)
    app.include_router(health.router, prefix="/api/v1")
    app.include_router(auth.router, prefix="/api/v1")
    app.include_router(datasets.router, prefix="/api/v1")
    app.include_router(catalog.router, prefix="/api/v1")
    app.include_router(menu.router, prefix="/api/v1")  # before jobs: POST /jobs/plan
    app.include_router(jobs.router, prefix="/api/v1")
    return app


app = create_app()
