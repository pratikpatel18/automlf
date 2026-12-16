import pytest
from alembic import command
from sqlalchemy import create_engine, inspect

from automl_forge.db import models  # noqa: F401
from automl_forge.db.base import Base

from .conftest import alembic_config

pytestmark = pytest.mark.integration


def _tables(url) -> set[str]:
    engine = create_engine(url)
    try:
        return set(inspect(engine).get_table_names())
    finally:
        engine.dispose()


def test_up_down_up(fresh_db_url):
    cfg = alembic_config(fresh_db_url)
    command.upgrade(cfg, "head")
    assert _tables(fresh_db_url) == set(Base.metadata.tables) | {"alembic_version"}
    command.downgrade(cfg, "base")
    assert _tables(fresh_db_url) == {"alembic_version"}
    command.upgrade(cfg, "head")
    assert len(_tables(fresh_db_url)) == 14


def test_models_match_migration(fresh_db_url):
    """No drift: autogenerate would produce an empty diff."""
    from alembic.autogenerate import compare_metadata
    from alembic.migration import MigrationContext

    command.upgrade(alembic_config(fresh_db_url), "head")
    engine = create_engine(fresh_db_url)
    with engine.connect() as conn:
        diff = compare_metadata(
            MigrationContext.configure(conn, opts={"compare_type": True}), Base.metadata
        )
    engine.dispose()
    assert diff == []
