"""Delete what the user deleted and expire old rows (DATABASE.md §6). Run it daily.

docker compose exec api python -m scripts.cleanup_storage
"""

from sqlalchemy.orm import Session

from automl_forge.common.config import get_settings
from automl_forge.common.logging import configure_logging
from automl_forge.db.session import get_engine
from automl_forge.services.cleanup_service import purge_deleted_datasets, purge_old_rows
from automl_forge.storage.s3 import S3Storage


def main() -> None:
    configure_logging()
    settings = get_settings()
    with Session(get_engine()) as session:
        datasets = purge_deleted_datasets(session, settings, S3Storage(settings))
        rows = purge_old_rows(session)
    print(f"purged datasets: {datasets}; expired rows: {rows}")


if __name__ == "__main__":
    main()
