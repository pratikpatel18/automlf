from fastapi.testclient import TestClient

from automl_forge import __version__
from automl_forge.api.main import app


def test_health_ok():
    r = TestClient(app).get("/api/v1/health")
    assert r.status_code == 200
    assert r.json() == {"status": "ok", "version": __version__}
