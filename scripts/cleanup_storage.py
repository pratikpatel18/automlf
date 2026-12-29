"""Delete what the user deleted and expire old rows (DATABASE.md §6). The `cleanup` service of
docker-compose.yml runs it at every start and then once a day; by hand:

docker compose exec api python -m scripts.cleanup_storage
"""

from sqlalchemy.orm import Session

from automl_forge.common.config import get_settings
from automl_forge.common.logging import configure_logging
from automl_forge.db.session import get_engine
from automl_forge.services.cleanup_service import (
    purge_deleted_datasets,
    purge_mlflow,
    purge_old_rows,
)
from automl_forge.storage.s3 import S3Storage


def main() -> None:
    configure_logging()
    settings = get_settings()
    with Session(get_engine()) as session:
        storage = S3Storage(settings)
        datasets = purge_deleted_datasets(session, settings, storage)
        models = purge_mlflow(session, settings, storage)
        rows = purge_old_rows(session)
    print(f"purged datasets: {datasets}; MLflow jobs: {models}; expired rows: {rows}")


if __name__ == "__main__":
    main()
