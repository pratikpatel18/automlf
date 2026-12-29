import uuid
from pathlib import Path

import httpx
import pytest
from alembic import command
from alembic.config import Config
from fastapi.testclient import TestClient
from sqlalchemy import URL, create_engine, text, update
from sqlalchemy.orm import Session

from automl_forge.api.deps import get_storage
from automl_forge.api.main import app
from automl_forge.api.ratelimit import limiter
from automl_forge.common.config import Settings
from automl_forge.db.models import Dataset, Job
from automl_forge.db.session import get_session
from automl_forge.services.cleanup_service import purge_deleted_datasets, purge_mlflow
from automl_forge.storage.s3 import S3Storage


@pytest.fixture(scope="session")
def settings() -> Settings:
    """Settings from .env, pointed at the compose stack's published host ports."""
    if not Path(".env").exists():
        pytest.skip("no .env")
    try:
        httpx.get("http://127.0.0.1:8000/api/v1/health", timeout=3)
    except (httpx.HTTPError, OSError):
        pytest.skip("compose stack not running")
    return Settings(postgres_host="127.0.0.1", s3_endpoint_url="http://127.0.0.1:9000")


@pytest.fixture(scope="module")
def fresh_db_url(settings: Settings):
    """A throwaway database (superuser), so tests never touch the dev `automl` DB."""
    name = "automl_test_" + uuid.uuid4().hex[:8]

    def url(db: str) -> URL:
        return URL.create(
            "postgresql+psycopg", "postgres", settings.postgres_superuser_password,
            settings.postgres_host, settings.postgres_port, db,
        )  # fmt: skip

    admin = create_engine(url("postgres"), isolation_level="AUTOCOMMIT")
    with admin.connect() as c:
        c.execute(text(f'CREATE DATABASE "{name}"'))
    yield url(name)
    with admin.connect() as c:
        c.execute(text(f'DROP DATABASE "{name}" WITH (FORCE)'))
    admin.dispose()


def alembic_config(url: URL) -> Config:
    cfg = Config("alembic.ini")
    cfg.attributes["url"] = url
    return cfg


@pytest.fixture(scope="module")
def migrated_engine(fresh_db_url, settings):
    command.upgrade(alembic_config(fresh_db_url), "head")
    engine = create_engine(fresh_db_url)
    yield engine
    # only the database is throwaway: MinIO and MLflow are the developer's, so leave nothing there
    cfg = settings.model_copy(update={"mlflow_tracking_uri": "http://127.0.0.1:5000"})
    with Session(engine) as s:
        s.execute(update(Dataset).values(status="deleted"))
        s.execute(update(Job).values(status="cancelled"))
        purge_deleted_datasets(s, cfg, S3Storage(cfg))
        purge_mlflow(s, cfg, S3Storage(cfg))
    engine.dispose()


@pytest.fixture
def db(migrated_engine):
    with Session(migrated_engine, expire_on_commit=False) as s:
        yield s


@pytest.fixture
def client(migrated_engine, settings):
    """The real app wired to the throwaway DB and the compose MinIO (host ports)."""

    def override_session():
        with Session(migrated_engine, expire_on_commit=False) as s:
            yield s

    app.dependency_overrides[get_session] = override_session
    app.dependency_overrides[get_storage] = lambda: S3Storage(settings)
    limiter.enabled = False  # many auth calls from one IP
    yield TestClient(app, raise_server_exceptions=False)
    limiter.enabled = True
    limiter.reset()
    app.dependency_overrides.clear()
