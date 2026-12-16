from logging.config import fileConfig

from alembic import context
from sqlalchemy import create_engine

from automl_forge.common.config import get_settings
from automl_forge.db import models  # noqa: F401  (registers tables on Base.metadata)
from automl_forge.db.base import Base

config = context.config
if config.config_file_name:
    fileConfig(config.config_file_name)

# Tests inject a URL via config.attributes["url"]; otherwise use the app settings.
url = config.attributes.get("url") or get_settings().database_url

with create_engine(url).connect() as connection:
    context.configure(connection=connection, target_metadata=Base.metadata, compare_type=True)
    with context.begin_transaction():
        context.run_migrations()
