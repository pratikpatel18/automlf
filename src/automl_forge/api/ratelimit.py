from slowapi import Limiter
from slowapi.util import get_remote_address

# shortcut: in-memory counters per worker process (2 uvicorn workers => ~2x the stated limit) and
# the client IP is the direct peer (behind Caddy that is the proxy). Phase 22: shared store +
# X-Forwarded-For handling.
limiter = Limiter(key_func=get_remote_address)

AUTH_LIMIT = "10/minute"
PLAN_LIMIT = "30/minute"  # each preview reads and processes a dataset
JOB_LIMIT = "30/hour"  # POST /jobs and rerun (API.md §3)
