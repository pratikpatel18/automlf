import json
from types import SimpleNamespace

import httpx
import pytest

from automl_forge.ui import session
from automl_forge.ui.api_client import ApiClient, ApiError

PAIR = {"access_token": "a1", "refresh_token": "r1", "token_type": "bearer", "expires_in": 900}


def make(handler, tokens=None):
    http = httpx.Client(base_url="http://api/api/v1", transport=httpx.MockTransport(handler))
    return ApiClient(http=http, tokens=tokens)


def test_login_stores_the_tokens_and_later_calls_send_the_bearer():
    seen = []

    def handler(req):
        seen.append((req.url.path, req.headers.get("authorization")))
        return httpx.Response(200, json=PAIR if req.url.path.endswith("login") else {"id": "u"})

    c = make(handler)
    c.login("a@b.co", "pw")
    assert c.logged_in and c.me() == {"id": "u"}
    assert seen == [("/api/v1/auth/login", None), ("/api/v1/auth/me", "Bearer a1")]


def test_an_expired_token_is_refreshed_once_and_the_call_retried():
    calls = []

    def handler(req):
        calls.append(req.url.path)
        if req.url.path.endswith("refresh"):
            assert json.loads(req.content) == {"refresh_token": "r1"}
            return httpx.Response(200, json={**PAIR, "access_token": "a2", "refresh_token": "r2"})
        ok = req.headers["authorization"] == "Bearer a2"
        return httpx.Response(200, json={"items": []}) if ok else httpx.Response(401, json={})

    c = make(handler, {"access_token": "a1", "refresh_token": "r1"})
    assert c.list_datasets() == []
    assert c.tokens["refresh_token"] == "r2"  # rotation: the new refresh token replaces the old
    assert calls == ["/api/v1/datasets", "/api/v1/auth/refresh", "/api/v1/datasets"]


def test_a_failed_refresh_ends_the_session_instead_of_looping():
    def handler(req):
        return httpx.Response(401, json={"detail": "bad"})

    c = make(handler, {"access_token": "a1", "refresh_token": "r1"})
    with pytest.raises(ApiError) as e:
        c.list_datasets()
    assert e.value.status == 401 and not c.logged_in


def test_api_problems_become_apierror_with_the_rule_list():
    body = {"detail": "The configuration has errors", "errors": [{"rule": "V-16", "message": "x"}]}
    c = make(lambda r: httpx.Response(422, json=body), {"access_token": "a"})
    with pytest.raises(ApiError) as e:
        c.create_job({})
    assert e.value.status == 422 and e.value.errors[0]["rule"] == "V-16"
    assert "configuration" in e.value.detail


def test_a_non_json_error_and_a_dead_server_are_readable():
    c = make(lambda r: httpx.Response(502, text="<html>bad gateway</html>"), {"access_token": "a"})
    with pytest.raises(ApiError) as e:
        c.me()
    assert e.value.status == 502 and "html" not in e.value.detail

    def down(req):
        raise httpx.ConnectError("refused")

    with pytest.raises(ApiError) as e2:
        make(down, {"access_token": "a"}).me()
    assert e2.value.status == 0 and "reach" in e2.value.detail


def test_upload_sends_the_file_and_optional_name_as_multipart():
    got = {}

    def handler(req):
        got["ctype"], got["body"] = req.headers["content-type"], req.content
        return httpx.Response(201, json={"id": "d1"})

    c = make(handler, {"access_token": "a"})
    assert c.upload("t.csv", b"a,b\n1,2\n", "Mine") == {"id": "d1"}
    assert got["ctype"].startswith("multipart/form-data")
    assert b'filename="t.csv"' in got["body"] and b"a,b" in got["body"] and b"Mine" in got["body"]


def test_logout_clears_tokens_even_when_the_server_refuses():
    c = make(lambda r: httpx.Response(401, json={}), {"access_token": "a", "refresh_token": "r"})
    c.logout()
    assert not c.logged_in and c.tokens == {}


def test_menu_sends_only_the_params_that_are_set():
    urls = []

    def handler(req):
        urls.append(str(req.url))
        return httpx.Response(200, json={})

    c = make(handler, {"access_token": "a"})
    c.menu()
    c.menu("d1", "Churn")
    assert (
        urls[0].endswith("/options/menu")
        and "dataset_id=d1" in urls[1]
        and "target=Churn" in urls[1]
    )


@pytest.mark.parametrize(
    ("proxy", "header", "sent"),
    [
        ("1", "203.0.113.7", "203.0.113.7"),
        ("1", "6.6.6.6, 203.0.113.7", "203.0.113.7"),
        ("1", None, None),
        ("", "6.6.6.6", None),
    ],
)
def test_the_dashboard_tells_the_api_who_the_visitor_is(monkeypatch, proxy, header, sent):
    """The last address, and only behind a proxy: the rest is whatever the visitor wrote."""
    monkeypatch.setenv("BEHIND_PROXY", proxy)
    headers = {"X-Forwarded-For": header} if header else {}
    monkeypatch.setattr(session.st, "context", SimpleNamespace(headers=headers))
    monkeypatch.setattr(session.st, "session_state", {})
    assert session.client().http.headers.get("x-forwarded-for") == sent
