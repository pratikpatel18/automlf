from fastapi import FastAPI
from slowapi.middleware import SlowAPIMiddleware
from starlette.middleware.cors import CORSMiddleware

from automl_forge.api.errors import register_handlers
from automl_forge.api.middleware import (
    BodyLimitMiddleware,
    RequestIdMiddleware,
    SecurityHeadersMiddleware,
)
from automl_forge.api.ratelimit import limiter
from automl_forge.api.routers import admin, auth, catalog, datasets, deployments, health, jobs, menu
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
    app.add_middleware(SlowAPIMiddleware)  # the default per-user limit on undecorated routes
    app.add_middleware(RequestIdMiddleware)
    origins = [
        o.strip() for o in settings.cors_origins.split(",") if o.strip() and o.strip() != "*"
    ]
    app.add_middleware(  # never "*" with credentials (S-WEB-3)
        CORSMiddleware,
        allow_origins=origins,
        allow_credentials=True,
        allow_methods=["GET", "POST", "PATCH", "DELETE"],
        allow_headers=["Authorization", "Content-Type", "X-Request-ID"],
    )
    app.add_middleware(SecurityHeadersMiddleware, hsts=prod)  # outermost: also on 413/429/500
    register_handlers(app)
    app.include_router(health.router, prefix="/api/v1")
    app.include_router(auth.router, prefix="/api/v1")
    app.include_router(datasets.router, prefix="/api/v1")
    app.include_router(catalog.router, prefix="/api/v1")
    app.include_router(menu.router, prefix="/api/v1")  # before jobs: POST /jobs/plan
    app.include_router(jobs.router, prefix="/api/v1")
    app.include_router(deployments.router, prefix="/api/v1")
    app.include_router(admin.router, prefix="/api/v1")
    return app


app = create_app()
