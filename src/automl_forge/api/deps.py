from fastapi import Depends
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from sqlalchemy.orm import Session

from automl_forge.api.security import decode_access_token
from automl_forge.common.config import Settings, get_settings
from automl_forge.common.errors import ForbiddenError, UnauthorizedError
from automl_forge.db.models import User
from automl_forge.db.session import get_session
from automl_forge.storage.s3 import S3Storage

_bearer = HTTPBearer(auto_error=False)  # auto_error off so we answer with our own problem+json


def current_user(
    creds: HTTPAuthorizationCredentials | None = Depends(_bearer),
    session: Session = Depends(get_session),
    settings: Settings = Depends(get_settings),
) -> User:
    if creds is None:
        raise UnauthorizedError("Missing bearer token")
    user = session.get(User, decode_access_token(creds.credentials, settings))
    if user is None or not user.is_active:
        raise UnauthorizedError("Invalid or expired token")
    return user


def admin_user(user: User = Depends(current_user)) -> User:
    if user.role != "admin":
        raise ForbiddenError("Admin role required")
    return user


def get_storage() -> S3Storage:
    return S3Storage()
