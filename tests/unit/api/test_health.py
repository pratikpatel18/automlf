from fastapi.testclient import TestClient

from automl_forge import __version__
from automl_forge.api.main import app
from automl_forge.api.routers import health

client = TestClient(app, raise_server_exceptions=False)


def test_health_ok():
    r = client.get("/api/v1/health")
    assert r.status_code == 200
    assert r.json() == {"status": "ok", "version": __version__}


def test_request_id_generated_and_echoed():
    assert client.get("/api/v1/health").headers["X-Request-ID"]
    r = client.get("/api/v1/health", headers={"X-Request-ID": "abc-123"})
    assert r.headers["X-Request-ID"] == "abc-123"


def test_unknown_route_is_problem_json():
    r = client.get("/api/v1/nope", headers={"X-Request-ID": "rid-1"})
    assert r.status_code == 404
    assert r.headers["content-type"].startswith("application/problem+json")
    body = r.json()
    assert body["status"] == 404
    assert body["request_id"] == "rid-1"
    assert body["instance"] == "/api/v1/nope"


def test_unhandled_error_hides_details(monkeypatch):
    def boom():
        raise RuntimeError("secret internals")

    monkeypatch.setattr(health, "run_checks", boom)
    r = client.get("/api/v1/ready")
    assert r.status_code == 500
    assert "secret internals" not in r.text
    assert r.json()["title"] == "Internal error"


def test_ready_503_lists_failing(monkeypatch):
    monkeypatch.setattr(health, "run_checks", lambda: ["minio"])
    r = client.get("/api/v1/ready")
    assert r.status_code == 503
    assert r.json() == {"status": "not_ready", "failing": ["minio"]}


def test_ready_200(monkeypatch):
    monkeypatch.setattr(health, "run_checks", lambda: [])
    assert client.get("/api/v1/ready").json() == {"status": "ready"}
