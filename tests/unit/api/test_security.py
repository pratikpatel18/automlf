import uuid
from datetime import UTC, datetime, timedelta

import jwt
import pytest

from automl_forge.api.deps import admin_user
from automl_forge.api.security import (
    create_access_token,
    decode_access_token,
    hash_password,
    hash_token,
    new_refresh_token,
    verify_password,
)
from automl_forge.common.config import Settings
from automl_forge.common.errors import ForbiddenError, UnauthorizedError, ValidationFailed
from automl_forge.db.models import User
from automl_forge.services.auth_service import check_password

S = Settings(_env_file=None, secret_key="k" * 48)
UID = uuid.uuid4()


def _token(**override) -> str:
    now = datetime.now(UTC)
    payload = {"sub": str(UID), "iat": now, "exp": now + timedelta(minutes=5), "jti": "j"}
    payload.update(override)
    return jwt.encode({k: v for k, v in payload.items() if v is not None}, "k" * 48, "HS256")


def test_hash_is_bcrypt_cost_12_and_verifies():
    h = hash_password("correct horse battery")
    assert h.startswith("$2b$12$")
    assert verify_password("correct horse battery", h)
    assert not verify_password("wrong", h)


def test_token_roundtrip():
    assert decode_access_token(create_access_token(UID, S), S) == UID


@pytest.mark.parametrize(
    "token",
    [
        pytest.param(_token(exp=datetime.now(UTC) - timedelta(seconds=5)), id="expired"),
        pytest.param(_token(jti=None), id="missing-jti"),
        pytest.param(_token(sub=None), id="missing-sub"),
        pytest.param(_token(sub="not-a-uuid"), id="bad-sub"),
        pytest.param(jwt.encode({"sub": str(UID)}, "wrong-key" * 6, "HS256"), id="wrong-secret"),
        pytest.param(
            jwt.encode(
                {"sub": str(UID), "iat": 1, "exp": 9999999999, "jti": "j"}, None, algorithm="none"
            ),
            id="alg-none",
        ),
        pytest.param(_token()[:-3] + "abc", id="tampered-signature"),
        pytest.param("garbage", id="garbage"),
    ],
)
def test_bad_tokens_rejected(token):
    with pytest.raises(UnauthorizedError):
        decode_access_token(token, S)


def test_refresh_token_is_random_and_only_hash_matches():
    (raw1, h1), (raw2, _) = new_refresh_token(), new_refresh_token()
    assert raw1 != raw2
    assert hash_token(raw1) == h1 != raw1


def test_password_policy():
    check_password("a-long-enough-pass")
    for bad in ("short", "password123", "PASSWORD123", "x" * 73):
        with pytest.raises(ValidationFailed) as e:
            check_password(bad)
        assert e.value.errors[0]["field"] == "password"
    with pytest.raises(ValidationFailed):
        check_password("me@example.com", "ME@example.com")


def test_admin_user_dependency():
    admin_user(User(role="admin"))
    with pytest.raises(ForbiddenError):
        admin_user(User(role="user"))
