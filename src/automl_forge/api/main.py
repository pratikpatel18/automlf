from fastapi import FastAPI

from automl_forge.api.routers import health

app = FastAPI(title="AutoML Forge", docs_url="/docs")
app.include_router(health.router, prefix="/api/v1")
