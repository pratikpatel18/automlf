from fastapi import APIRouter, Depends, Request, Response
from slowapi.util import get_remote_address
from sqlalchemy.orm import Session

from automl_forge.api.deps import current_user
from automl_forge.api.ratelimit import AUTH_LIMIT, limiter
from automl_forge.api.schemas.auth import LoginIn, RefreshIn, RegisterIn, TokenPair, UserOut
from automl_forge.common.config import Settings, get_settings
from automl_forge.db.models import User
from automl_forge.db.session import get_session
from automl_forge.services.auth_service import AuthService

router = APIRouter(prefix="/auth", tags=["auth"])


def _service(
    session: Session = Depends(get_session), settings: Settings = Depends(get_settings)
) -> AuthService:
    return AuthService(session, settings)


@router.post("/register", status_code=201, response_model=UserOut)
@limiter.limit(AUTH_LIMIT, key_func=get_remote_address)
def register(request: Request, body: RegisterIn, svc: AuthService = Depends(_service)) -> User:
    return svc.register(body.email, body.password, body.full_name)


@router.post("/login", response_model=TokenPair)
@limiter.limit(AUTH_LIMIT, key_func=get_remote_address)
def login(request: Request, body: LoginIn, svc: AuthService = Depends(_service)) -> TokenPair:
    ip = request.client.host if request.client else None
    return svc.login(body.email, body.password, ip, request.headers.get("user-agent"))


@router.post("/refresh", response_model=TokenPair)
@limiter.limit(AUTH_LIMIT, key_func=get_remote_address)
def refresh(request: Request, body: RefreshIn, svc: AuthService = Depends(_service)) -> TokenPair:
    return svc.refresh(body.refresh_token)


@router.post("/logout", status_code=204)
@limiter.limit(AUTH_LIMIT, key_func=get_remote_address)
def logout(
    request: Request,
    body: RefreshIn,
    user: User = Depends(current_user),
    svc: AuthService = Depends(_service),
) -> Response:
    svc.logout(user, body.refresh_token)
    return Response(status_code=204)


@router.get("/me", response_model=UserOut)
def me(user: User = Depends(current_user)) -> User:
    return user
