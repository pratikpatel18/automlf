from fastapi import Request
from slowapi import Limiter
from slowapi.util import get_remote_address

from automl_forge.api.security import decode_access_token
from automl_forge.common.config import get_settings
from automl_forge.common.errors import UnauthorizedError


def user_key(request: Request) -> str:
    """The signed-in user's id, else the client IP (API.md §0: limits are per user)."""
    auth = request.headers.get("authorization", "")
    if auth.lower().startswith("bearer "):
        try:
            return f"user:{decode_access_token(auth[7:], get_settings())}"
        except UnauthorizedError:
            pass  # a bad token must not buy a separate bucket: count it against the IP
    return f"ip:{get_remote_address(request)}"


# shortcut: in-memory counters per worker process (2 uvicorn workers => ~2x the stated limit);
# move to a shared store (Redis) for more workers or hosts. Behind Caddy the client IP comes from
# X-Forwarded-For (docker-compose.prod.yml starts uvicorn with --proxy-headers).
limiter = Limiter(key_func=user_key, default_limits=["300/minute"])

AUTH_LIMIT = "10/minute"  # keyed by IP: there is no user yet
PLAN_LIMIT = "30/minute"  # each preview reads and processes a dataset
JOB_LIMIT = "30/hour"  # POST /jobs and rerun (API.md §3)
UPLOAD_LIMIT = "20/hour"
