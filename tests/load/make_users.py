"""Creates N load-test users straight in the database and prints one access token per line.

python -m tests.load.make_users 20 > tokens.txt          (POSTGRES_HOST=127.0.0.1 on the host)
python -m tests.load.make_users --delete                 removes them again, with their files
"""

import sys
import uuid

from sqlalchemy import delete, func, select, update
from sqlalchemy.orm import Session

from automl_forge.api.security import create_access_token
from automl_forge.common.config import Settings, get_settings
from automl_forge.db.models import Dataset, User
from automl_forge.db.session import get_session
from automl_forge.services.auth_service import AuthService
from automl_forge.services.cleanup_service import purge_deleted_datasets, purge_mlflow
from automl_forge.storage.s3 import S3Storage

PREFIX, PASSWORD = "load-", "a-long-enough-password"


def remove(session: Session, settings: Settings) -> int:
    """Soft-deletes the load users' datasets, purges them (files, jobs, MLflow) the way the
    cleanup script does, then deletes the users. Users with a job still running are kept."""
    users = User.email.like(f"{PREFIX}%@example.com")
    ids = select(User.id).where(users)
    session.execute(update(Dataset).where(Dataset.owner_id.in_(ids)).values(status="deleted"))
    session.commit()
    storage = S3Storage(settings)
    purged = purge_deleted_datasets(session, settings, storage)
    purge_mlflow(session, settings, storage)
    still = select(Dataset.owner_id).where(Dataset.owner_id.in_(ids))
    gone = session.execute(delete(User).where(users, User.id.not_in(still)))
    session.commit()
    kept = session.scalar(select(func.count()).select_from(User).where(users))
    print(f"purged {purged} datasets, deleted {getattr(gone, 'rowcount', 0)} users, "
          f"{kept} kept (a job still running)", file=sys.stderr)  # fmt: skip
    return 1 if kept else 0


def main(argv: list[str]) -> int:
    settings = get_settings()
    session = next(get_session())
    if argv[:1] == ["--delete"]:
        return remove(session, settings)
    svc = AuthService(session, settings)
    for _ in range(int(argv[0]) if argv else 20):
        user = svc.register(f"{PREFIX}{uuid.uuid4().hex[:10]}@example.com", PASSWORD, None)
        print(create_access_token(user.id, settings))
    session.commit()
    left = session.scalars(select(User.email).where(User.email.like(f"{PREFIX}%"))).all()
    print(f"{len(left)} load users exist", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
