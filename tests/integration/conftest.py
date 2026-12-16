import uuid
from pathlib import Path

import httpx
import pytest
from alembic import command
from alembic.config import Config
from sqlalchemy import URL, create_engine, text

from automl_forge.common.config import Settings


@pytest.fixture(scope="session")
def settings() -> Settings:
    """Settings from .env, pointed at the compose stack's published host ports."""
    if not Path(".env").exists():
        pytest.skip("no .env")
    try:
        httpx.get("http://localhost:8000/api/v1/health", timeout=3)
    except (httpx.HTTPError, OSError):
        pytest.skip("compose stack not running")
    return Settings(postgres_host="localhost", s3_endpoint_url="http://localhost:9000")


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
def migrated_engine(fresh_db_url):
    command.upgrade(alembic_config(fresh_db_url), "head")
    engine = create_engine(fresh_db_url)
    yield engine
    engine.dispose()
