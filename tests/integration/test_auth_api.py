import uuid
from datetime import UTC, datetime, timedelta

import jwt
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import select, text
from uvicorn.middleware.proxy_headers import ProxyHeadersMiddleware

from automl_forge.api.main import app
from automl_forge.api.ratelimit import limiter
from automl_forge.common.config import get_settings
from automl_forge.db.models import AuditEvent, RefreshToken, User
from automl_forge.ui.api_client import ApiClient, ApiError

pytestmark = pytest.mark.integration
PASSWORD = "a-long-enough-pass"


def _register(client, email=None, password=PASSWORD):
    email = email or f"{uuid.uuid4().hex[:10]}@example.com"
    r = client.post("/api/v1/auth/register", json={"email": email, "password": password})
    return email, r


def _login(client, email, password=PASSWORD):
    return client.post("/api/v1/auth/login", json={"email": email, "password": password})


def _auth(tokens):
    return {"Authorization": f"Bearer {tokens['access_token']}"}


def test_register_and_password_hash(client, db):
    email, r = _register(client)
    assert r.status_code == 201
    assert set(r.json()) == {"id", "email", "full_name", "role"}
    assert r.json()["role"] == "user"
    stored = db.scalar(select(User.password_hash).where(User.email == email))
    assert stored.startswith("$2b$12$")  # S-AUTH-1


def test_register_duplicate_is_409_case_insensitive(client):
    email, _ = _register(client)
    _, r = _register(client, email.upper())
    assert r.status_code == 409


@pytest.mark.parametrize("password", ["short", "password123", "x" * 80])
def test_register_weak_password_422(client, password):
    _, r = _register(client, password=password)
    assert r.status_code == 422
    assert r.json()["errors"][0]["field"] == "password"


def test_register_rejects_unknown_fields_and_bad_email(client):
    r = client.post(
        "/api/v1/auth/register", json={"email": "a@b.co", "password": PASSWORD, "role": "admin"}
    )
    assert r.status_code == 422
    r = client.post("/api/v1/auth/register", json={"email": "not-an-email", "password": PASSWORD})
    assert r.status_code == 422


def test_protected_route_needs_token(client):
    r = client.get("/api/v1/auth/me")
    assert r.status_code == 401
    assert r.headers["www-authenticate"] == "Bearer"
    email, _ = _register(client)
    tokens = _login(client, email).json()
    me = client.get("/api/v1/auth/me", headers=_auth(tokens))
    assert me.status_code == 200
    assert me.json()["email"] == email


def test_bad_tokens_401(client):
    email, _ = _register(client)
    tokens = _login(client, email).json()
    assert (
        client.get("/api/v1/auth/me", headers={"Authorization": "Bearer junk"}).status_code == 401
    )
    bad = tokens["access_token"][:-3] + "abc"
    assert (
        client.get("/api/v1/auth/me", headers={"Authorization": f"Bearer {bad}"}).status_code == 401
    )
    uid = jwt.decode(tokens["access_token"], options={"verify_signature": False})["sub"]
    now = datetime.now(UTC)
    expired = jwt.encode(
        {
            "sub": uid,
            "iat": now - timedelta(hours=1),
            "exp": now - timedelta(minutes=1),
            "jti": "j",
        },
        get_settings().secret_key,
        "HS256",
    )
    assert (
        client.get("/api/v1/auth/me", headers={"Authorization": f"Bearer {expired}"}).status_code
        == 401
    )


def test_same_error_for_unknown_email_and_wrong_password(client):
    email, _ = _register(client)
    a = _login(client, "nobody@example.com")
    b = _login(client, email, "wrong-password-123")
    assert a.status_code == b.status_code == 401
    assert a.json()["detail"] == b.json()["detail"]  # S-AUTH-6


def test_lockout_after_five_failures(client, db):
    email, _ = _register(client)
    for _i in range(5):
        assert _login(client, email, "wrong-password-123").status_code == 401
    r = _login(client, email)  # correct password, but the account is locked
    assert r.status_code == 401
    assert r.json()["detail"] == "Invalid credentials"
    db.execute(
        text("update users set locked_until = now() - interval '1 minute' where email = :e"),
        {"e": email},
    )
    db.commit()
    assert _login(client, email).status_code == 200


def test_login_events_are_audited(client, db):
    email, _ = _register(client)
    _login(client, "nobody@example.com")
    _login(client, email, "wrong-password-123")
    _login(client, email)
    uid = db.scalar(select(User.id).where(User.email == email))
    events = db.scalars(select(AuditEvent.event).where(AuditEvent.user_id == uid)).all()
    assert sorted(events) == ["login_failed", "login_success"]
    assert db.scalar(
        select(AuditEvent.id).where(
            AuditEvent.user_id.is_(None), AuditEvent.event == "login_failed"
        )
    )


def test_refresh_rotation_and_reuse_detection(client, db):
    email, _ = _register(client)
    first = _login(client, email).json()
    second = client.post("/api/v1/auth/refresh", json={"refresh_token": first["refresh_token"]})
    assert second.status_code == 200
    second = second.json()
    assert second["refresh_token"] != first["refresh_token"]
    # reusing the rotated token fails and burns the whole token family
    assert (
        client.post(
            "/api/v1/auth/refresh", json={"refresh_token": first["refresh_token"]}
        ).status_code
        == 401
    )
    assert (
        client.post(
            "/api/v1/auth/refresh", json={"refresh_token": second["refresh_token"]}
        ).status_code
        == 401
    )
    assert (
        client.post("/api/v1/auth/refresh", json={"refresh_token": "never-issued"}).status_code
        == 401
    )


def test_refresh_tokens_stored_hashed(client, db):
    email, _ = _register(client)
    tokens = _login(client, email).json()
    hashes = db.scalars(select(RefreshToken.token_hash)).all()
    assert tokens["refresh_token"] not in hashes
    assert all(len(h) == 64 for h in hashes)


def test_logout_revokes_refresh_token(client):
    email, _ = _register(client)
    tokens = _login(client, email).json()
    r = client.post(
        "/api/v1/auth/logout",
        json={"refresh_token": tokens["refresh_token"]},
        headers=_auth(tokens),
    )
    assert r.status_code == 204
    assert (
        client.post(
            "/api/v1/auth/refresh", json={"refresh_token": tokens["refresh_token"]}
        ).status_code
        == 401
    )
    assert (
        client.post("/api/v1/auth/logout", json={"refresh_token": "x"}).status_code == 401
    )  # needs a token


def test_logout_cannot_revoke_another_users_token(client):
    a, _ = _register(client)
    b, _ = _register(client)
    ta, tb = _login(client, a).json(), _login(client, b).json()
    client.post(
        "/api/v1/auth/logout", json={"refresh_token": tb["refresh_token"]}, headers=_auth(ta)
    )
    assert (
        client.post("/api/v1/auth/refresh", json={"refresh_token": tb["refresh_token"]}).status_code
        == 200
    )


def test_deactivated_user_loses_access(client, db):
    email, _ = _register(client)
    tokens = _login(client, email).json()
    db.execute(text("update users set is_active = false where email = :e"), {"e": email})
    db.commit()
    assert client.get("/api/v1/auth/me", headers=_auth(tokens)).status_code == 401
    assert _login(client, email).status_code == 401
    assert (
        client.post(
            "/api/v1/auth/refresh", json={"refresh_token": tokens["refresh_token"]}
        ).status_code
        == 401
    )


def test_the_sign_in_limit_is_per_visitor_of_the_dashboard(client):
    """docker-compose.yml starts the API like this; the dashboard is one address for all visitors."""
    limiter.enabled = True
    limiter.reset()
    http = TestClient(
        ProxyHeadersMiddleware(app, trusted_hosts="*"), base_url="http://testserver/api/v1"
    )

    def sign_in(visitor):
        with pytest.raises(ApiError) as e:
            ApiClient(http=http, visitor=visitor).login("nobody@example.com", "wrong-password")
        return e.value.status

    assert [sign_in("203.0.113.7") for _ in range(11)] == [401] * 10 + [429]
    assert sign_in("203.0.113.8") == 401


def test_auth_routes_are_rate_limited(client):
    limiter.enabled = True
    limiter.reset()
    codes = [_login(client, "nobody@example.com").status_code for _ in range(12)]
    assert codes[:10] == [401] * 10
    assert codes[10:] == [429, 429]
    r = _login(client, "nobody@example.com")
    assert r.headers["retry-after"] == "60"
    assert r.headers["content-type"].startswith("application/problem+json")
