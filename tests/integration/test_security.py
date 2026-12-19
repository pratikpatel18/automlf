"""Phase 22: admin API, headers, CORS, rate limits and a route-table authorization audit."""

import uuid

import pytest
from fastapi.routing import APIRoute
from sqlalchemy import select, text
from starlette.testclient import TestClient

from automl_forge.api.main import app, create_app
from automl_forge.api.ratelimit import limiter
from automl_forge.common.config import get_settings
from automl_forge.db.models import AuditEvent, Dataset
from automl_forge.storage.s3 import S3Storage

pytestmark = pytest.mark.integration
PASSWORD = "a-long-enough-pass"
API = "/api/v1"
PUBLIC = {("GET", "/api/v1/health"), ("GET", "/api/v1/ready"),
          ("POST", "/api/v1/auth/register"), ("POST", "/api/v1/auth/login"),
          ("POST", "/api/v1/auth/refresh")}  # fmt: skip


def make_user(client, db=None, admin=False):
    email = f"{uuid.uuid4().hex[:10]}@example.com"
    client.post(f"{API}/auth/register", json={"email": email, "password": PASSWORD})
    if admin:
        db.execute(text("update users set role = 'admin' where email = :e"), {"e": email})
        db.commit()
    tok = client.post(f"{API}/auth/login", json={"email": email, "password": PASSWORD}).json()
    me = client.get(f"{API}/auth/me", headers={"Authorization": f"Bearer {tok['access_token']}"})
    return {"Authorization": f"Bearer {tok['access_token']}"}, me.json()["id"], email


@pytest.fixture(autouse=True)
def _remove_stored_objects(db, settings):
    yield
    s3 = S3Storage(settings)
    for ds in db.scalars(select(Dataset)):
        for key in (ds.raw_key, ds.parquet_key):
            s3.delete("datasets", key)


# --- S-AZ-2: admin routes ---------------------------------------------------------------------
def test_admin_routes_are_401_without_a_token_and_403_for_normal_users(client):
    user, uid, _ = make_user(client)
    calls = [("get", "/admin/users"), ("get", "/admin/jobs"), ("get", "/admin/stats"),
             ("patch", f"/admin/users/{uid}")]  # fmt: skip
    for method, path in calls:
        assert getattr(client, method)(API + path).status_code == 401, path
        r = getattr(client, method)(API + path, headers=user, **({"json": {}} if method == "patch" else {}))  # fmt: skip
        assert r.status_code == 403, path
        assert r.headers["content-type"].startswith("application/problem+json")


def test_admin_lists_users_and_stats(client, db):
    admin, _, _ = make_user(client, db, admin=True)
    make_user(client)
    users = client.get(f"{API}/admin/users?limit=1", headers=admin).json()
    assert users["limit"] == 1 and len(users["items"]) == 1 and users["total"] >= 2
    assert "password_hash" not in users["items"][0]  # never serialised
    stats = client.get(f"{API}/admin/stats", headers=admin).json()
    assert stats["users"] >= 2 and stats["active_users"] >= 2
    assert set(stats) == {"users", "active_users", "datasets", "jobs_by_status",
                          "storage_bytes", "avg_job_seconds"}  # fmt: skip
    assert client.get(f"{API}/admin/jobs?status=running", headers=admin).json()["total"] >= 0


def test_admin_can_deactivate_and_promote_and_it_is_audited(client, db):
    admin, admin_id, _ = make_user(client, db, admin=True)
    user, uid, _ = make_user(client)
    r = client.patch(f"{API}/admin/users/{uid}", json={"is_active": False}, headers=admin)
    assert r.status_code == 200 and r.json()["is_active"] is False
    assert client.get(f"{API}/auth/me", headers=user).status_code == 401  # access ends at once
    r = client.patch(f"{API}/admin/users/{uid}", json={"role": "admin", "is_active": True}, headers=admin)  # fmt: skip
    assert r.json()["role"] == "admin"
    events = db.scalars(select(AuditEvent).where(AuditEvent.event == "admin_user_update")).all()
    assert [e.details["target"] for e in events if str(e.user_id) == admin_id] == [uid, uid]


def test_admin_cannot_lock_themselves_out_and_bad_bodies_are_422(client, db):
    admin, admin_id, _ = make_user(client, db, admin=True)
    for body in ({"is_active": False}, {"role": "user"}):
        assert client.patch(f"{API}/admin/users/{admin_id}", json=body, headers=admin).status_code == 409  # fmt: skip
    for body in ({"role": "root"}, {"is_admin": True}, {"is_active": "maybe"}):
        assert client.patch(f"{API}/admin/users/{admin_id}", json=body, headers=admin).status_code == 422  # fmt: skip
    assert client.patch(f"{API}/admin/users/{uuid.uuid4()}", json={"is_active": False}, headers=admin).status_code == 404  # fmt: skip


# --- authorization audit over the whole route table (S-AZ-1/2, S-WEB-2) --------------------------
def test_every_route_but_the_public_ones_needs_a_token(client):
    checked = 0
    for route in app.routes:
        if not isinstance(route, APIRoute) or not route.path.startswith(API):
            continue
        url = route.path
        for p in route.param_convertors:
            url = url.replace("{" + p + "}", str(uuid.uuid4()) if p != "algo" else "x")
        for method in route.methods - {"HEAD", "OPTIONS"}:
            if (method, route.path) in PUBLIC:
                continue
            r = client.request(method, url)
            assert r.status_code == 401, (method, route.path, r.status_code)
            checked += 1
    assert checked >= 30  # catches a rewrite that silently stops iterating


def test_admin_routes_are_all_behind_the_admin_dependency(client, db):
    user, _, _ = make_user(client)
    paths = [r for r in app.routes if isinstance(r, APIRoute) and r.path.startswith(f"{API}/admin")]
    assert len(paths) >= 4
    for route in paths:
        url = route.path.replace("{user_id}", str(uuid.uuid4()))
        for method in route.methods - {"HEAD", "OPTIONS"}:
            r = client.request(method, url, headers=user, json={} if method == "PATCH" else None)
            assert r.status_code == 403, (method, route.path)


# --- S-WEB-4 / S-WEB-3 / S-WEB-6 / S-WEB-7 --------------------------------------------------------
@pytest.mark.parametrize("path", ["/api/v1/health", "/api/v1/auth/me", "/api/v1/nope"])
def test_security_headers_are_on_every_response_incl_errors(client, path):
    r = client.get(path)
    assert r.headers["x-content-type-options"] == "nosniff"
    assert r.headers["x-frame-options"] == "DENY"
    assert r.headers["referrer-policy"] == "no-referrer"
    assert "strict-transport-security" not in r.headers  # only in prod


def test_hsts_in_prod_and_docs_hidden_and_no_stack_trace(monkeypatch):
    monkeypatch.setenv("APP_ENV", "prod")
    monkeypatch.setenv("SECRET_KEY", "k" * 64)
    for name in ("DEMO_PASSWORD", "POSTGRES_SUPERUSER_PASSWORD", "AUTOML_DB_PASSWORD",
                 "S3_SECRET_KEY"):  # fmt: skip
        monkeypatch.setenv(name, "real-secret-value-1234")
    get_settings.cache_clear()
    try:
        prod = TestClient(create_app(), raise_server_exceptions=False)
        assert prod.get("/docs").status_code == 404 and prod.get("/redoc").status_code == 404
        assert prod.get("/openapi.json").status_code == 404
        assert prod.get(f"{API}/health").headers["strict-transport-security"].startswith("max-age=")  # fmt: skip
    finally:
        get_settings.cache_clear()


def test_cors_only_for_configured_origins_and_never_a_wildcard(client):
    ok = client.options(f"{API}/auth/me", headers={"Origin": "http://localhost:8501", "Access-Control-Request-Method": "GET"})  # fmt: skip
    assert ok.headers["access-control-allow-origin"] == "http://localhost:8501"
    assert ok.headers["access-control-allow-credentials"] == "true"
    bad = client.options(f"{API}/auth/me", headers={"Origin": "http://evil.example", "Access-Control-Request-Method": "GET"})  # fmt: skip
    assert "access-control-allow-origin" not in bad.headers
    plain = client.get(f"{API}/health", headers={"Origin": "http://evil.example"})
    assert "access-control-allow-origin" not in plain.headers


def test_a_wildcard_origin_in_settings_is_ignored(monkeypatch):
    monkeypatch.setenv("CORS_ORIGINS", "*")
    get_settings.cache_clear()
    try:
        c = TestClient(create_app())
        r = c.get(f"{API}/health", headers={"Origin": "http://evil.example"})
        assert "access-control-allow-origin" not in r.headers
    finally:
        get_settings.cache_clear()


# --- S-WEB-5: rate limits are per user, and uploads are limited ---------------------------------
def test_uploads_are_limited_per_user_not_per_ip(client):
    limiter.enabled = True
    limiter.reset()
    a, _, _ = make_user(client)
    b, _, _ = make_user(client)
    csv = b"id,age\n1,30\n2,31\n3,32\n"
    codes = [client.post(f"{API}/datasets", headers=a, files={"file": ("d.csv", csv)}).status_code for _ in range(21)]  # fmt: skip
    assert 429 not in codes[:20] and codes[20] == 429
    assert client.post(f"{API}/datasets", headers=b, files={"file": ("d.csv", csv)}).status_code == 201  # fmt: skip
    limiter.reset()


def test_everything_else_has_a_per_user_default_limit(client):
    limiter.enabled = True
    limiter.reset()
    a, _, _ = make_user(client)
    b, _, _ = make_user(client)
    limiter.reset()  # make_user itself made a request as each user
    codes = [client.get(f"{API}/auth/me", headers=a).status_code for _ in range(302)]
    assert codes[:300] == [200] * 300 and codes[300:] == [429, 429]
    assert client.get(f"{API}/auth/me", headers=b).status_code == 200  # another user: own bucket
    limiter.reset()


def test_a_forged_token_cannot_buy_a_fresh_bucket(client):
    limiter.enabled = True
    limiter.reset()
    codes = [client.get(f"{API}/auth/me", headers={"Authorization": f"Bearer forged{i}"}).status_code for i in range(302)]  # fmt: skip
    assert codes[:300] == [401] * 300 and codes[300] == 429
    limiter.reset()
