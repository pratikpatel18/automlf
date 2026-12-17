"""Create the demo user and upload the 3 demo datasets (idempotent).

docker compose exec api python -m scripts.seed_demo
"""

import shutil
import sys
import tempfile
from pathlib import Path

from sqlalchemy import select
from sqlalchemy.orm import Session

from automl_forge.common.config import get_settings
from automl_forge.common.errors import ConflictError, ValidationFailed
from automl_forge.db.models import Dataset, User
from automl_forge.db.session import get_engine
from automl_forge.services.auth_service import AuthService
from automl_forge.services.dataset_service import DatasetService
from automl_forge.storage.s3 import S3Storage

DEMO_EMAIL = "demo@automlforge.local"
SAMPLES = {
    "Titanic": "titanic.csv",
    "Telco Churn": "telco_churn.csv",
    "House Prices": "house_prices.csv",
}
SAMPLE_DIR = Path(__file__).resolve().parent.parent / "sample_data"


def main() -> int:
    settings = get_settings()
    with Session(get_engine(), expire_on_commit=False) as session:
        try:
            AuthService(session, settings).register(DEMO_EMAIL, settings.demo_password, "Demo User")
            print(f"created user {DEMO_EMAIL}")
        except ConflictError:
            print(f"user {DEMO_EMAIL} already exists")
        except ValidationFailed as exc:
            print(f"DEMO_PASSWORD in .env is not allowed: {exc.errors}", file=sys.stderr)
            return 1
        user = session.scalar(select(User).where(User.email == DEMO_EMAIL))
        service = DatasetService(session, settings, S3Storage(settings))
        for name, filename in SAMPLES.items():
            source = SAMPLE_DIR / filename
            if not source.exists():
                print(f"missing {source}; run python -m scripts.download_datasets", file=sys.stderr)
                return 1
            taken = session.scalar(
                select(Dataset.id).where(
                    Dataset.owner_id == user.id, Dataset.name == name, Dataset.status != "deleted"
                )
            )
            if taken:
                print(f"skip  {name} (already uploaded)")
                continue
            with tempfile.TemporaryDirectory() as tmp:
                copy = Path(tmp) / filename
                shutil.copyfile(source, copy)
                dataset, _ = service.upload(user, copy, filename, name)
            print(f"ok    {name}: {dataset.n_rows} rows x {dataset.n_cols} cols")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
