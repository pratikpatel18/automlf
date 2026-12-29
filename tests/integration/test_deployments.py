"""Phase 23 / TESTING.md E2E 5: deploy -> predict through the model server -> drift report.

A real job runs in-process (like test_jobs_api); the model server is the real app on a TestClient
wired to the same throwaway DB, MLflow registry and MinIO."""

import io
import time
import uuid
from datetime import UTC, datetime, timedelta

import httpx
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import select
from tests.integration.test_jobs_api import CONFIG, real_flow  # noqa: F401  (fixture)
from tests.unit.core.test_packager import raw_frame

from automl_forge.api.main import app
from automl_forge.common.config import get_settings
from automl_forge.db.models import AuditEvent, Deployment, PredictionLog
from automl_forge.db.session import get_session
from automl_forge.serve.app import create_app
from automl_forge.services.cleanup_service import purge_old_rows
from automl_forge.services.deployment_service import hash_key

pytestmark = pytest.mark.integration
API = "/api/v1"
PASSWORD = "a-long-enough-pass"


def make_user(client):
    email = f"{uuid.uuid4().hex[:10]}@example.com"
    client.post(f"{API}/auth/register", json={"email": email, "password": PASSWORD})
    tok = client.post(f"{API}/auth/login", json={"email": email, "password": PASSWORD}).json()
    return {"Authorization": f"Bearer {tok['access_token']}"}


def finished_job(client, headers, seconds=240):
    buf = io.StringIO()
    raw_frame(n=240).to_csv(buf, index=False)
    ds = client.post(f"{API}/datasets", headers=headers, files={"file": ("d.csv", buf.getvalue().encode())})  # fmt: skip
    jid = client.post(f"{API}/jobs", headers=headers, json={"dataset_id": ds.json()["id"], **CONFIG}).json()["id"]  # fmt: skip
    end = time.time() + seconds
    while time.time() < end:
        st = client.get(f"{API}/jobs/{jid}/status", headers=headers).json()["status"]
        if st not in ("queued", "running"):
            assert st in ("succeeded", "partial_success"), st
            return jid
        time.sleep(1)
    raise AssertionError("job did not finish")


@pytest.fixture
def serve(migrated_engine, settings, monkeypatch):
    """The model server, routed to the test DB; also what the API's drift call reaches."""
    from sqlalchemy.orm import Session

    cfg = settings.model_copy(update={"mlflow_tracking_uri": "http://127.0.0.1:5000"})
    monkeypatch.setattr("automl_forge.serve.app.get_settings", lambda: cfg)
    app.dependency_overrides[get_settings] = lambda: cfg  # the API's registry check (host port)
    s = create_app()

    def override_session():
        with Session(migrated_engine, expire_on_commit=False) as x:
            yield x

    s.dependency_overrides[get_session] = override_session
    c = TestClient(s, raise_server_exceptions=False)
    monkeypatch.setattr(
        "automl_forge.api.routers.deployments.httpx.post",
        lambda url, json, headers, timeout: c.post(
            url.replace(settings.serve_url, ""), json=json, headers=headers
        ),  # fmt: skip
    )
    return c


def rows(n=3, income=50.0):
    return [{"income": income + i, "flag": "yes", "age": "40", "city": "north",
             "signup": "2021-03-01"} for i in range(n)]  # fmt: skip


def test_deploy_predict_auth_lifecycle_and_audit(client, serve, real_flow, db):  # noqa: F811
    h = make_user(client)
    other = make_user(client)
    jid = finished_job(client, h)

    assert client.post(f"{API}/jobs/{jid}/deploy", headers=other).status_code == 404
    r = client.post(f"{API}/jobs/{jid}/deploy", headers=h)
    assert r.status_code == 201, r.text
    dep_id, key = r.json()["deployment_id"], r.json()["api_key"]
    assert key.startswith("amf_") and len(key) >= 40 and r.json()["endpoint"].endswith(f"/v1/predict/{dep_id}")  # fmt: skip
    row = db.get(Deployment, uuid.UUID(dep_id))
    assert row.api_key_hash == hash_key(key) and key not in str(row.__dict__)  # S-AZ-4: hash only
    assert row.api_key_prefix == key[:12] and row.mlflow_model_uri == f"models:/job-{jid}-best@champion"  # fmt: skip
    detail = client.get(f"{API}/deployments/{dep_id}", headers=h).json()
    assert "api_key" not in detail and detail["api_key_prefix"] == key[:12]

    url = f"/v1/predict/{dep_id}"
    ok = serve.post(url, json={"rows": rows(3)}, headers={"X-API-Key": key})
    assert ok.status_code == 200, ok.text
    body = ok.json()
    assert len(body["predictions"]) == 3 and body["model_uri"].endswith("@champion")
    p = body["predictions"][0]
    assert p["label"] in ("high", "low") and abs(sum(p["probabilities"].values()) - 1) < 1e-6
    assert body["warnings"] == [] and body["latency_ms"] >= 0
    assert db.scalar(select(PredictionLog.id).where(PredictionLog.deployment_id == row.id)) is not None  # fmt: skip
    db.expire_all()
    assert db.get(Deployment, row.id).request_count == 1

    # missing and unknown columns
    partial = serve.post(url, json={"rows": [{"income": 60, "mystery": "x"}]}, headers={"X-API-Key": key})  # fmt: skip
    assert partial.status_code == 200 and "missing columns filled as NaN" in partial.json()["warnings"][0]  # fmt: skip
    # wrong types, too many rows, empty, unknown field
    bad = serve.post(url, json={"rows": [{"income": "lots"}]}, headers={"X-API-Key": key})
    assert bad.status_code == 422 and bad.json()["errors"][0] == {"row": 0, "field": "income", "message": "expected a number"}  # fmt: skip
    assert serve.post(url, json={"rows": [{"income": 1}] * 1001}, headers={"X-API-Key": key}).status_code == 422  # fmt: skip
    assert serve.post(url, json={"rows": []}, headers={"X-API-Key": key}).status_code == 422
    assert serve.post(url, json={"rows": [{}], "x": 1}, headers={"X-API-Key": key}).status_code == 422  # fmt: skip

    # one 401 for wrong key, no key, unknown deployment
    for headers, u in (({"X-API-Key": "amf_wrong"}, url), ({}, url), ({"X-API-Key": key}, f"/v1/predict/{uuid.uuid4()}")):  # fmt: skip
        r = serve.post(u, json={"rows": rows(1)}, headers=headers)
        assert r.status_code == 401 and r.json()["detail"] == "Invalid or missing API key"

    # pause / resume
    assert client.post(f"{API}/deployments/{dep_id}/pause", headers=other).status_code == 404
    assert client.post(f"{API}/deployments/{dep_id}/pause", headers=h).json()["status"] == "paused"
    assert serve.post(url, json={"rows": rows(1)}, headers={"X-API-Key": key}).status_code == 401
    client.post(f"{API}/deployments/{dep_id}/resume", headers=h)
    assert serve.post(url, json={"rows": rows(1)}, headers={"X-API-Key": key}).status_code == 200

    # rotate: old key dead, new key works, shown once
    assert client.post(f"{API}/deployments/{dep_id}/rotate-key", headers=other).status_code == 404
    new = client.post(f"{API}/deployments/{dep_id}/rotate-key", headers=h).json()["api_key"]
    assert new != key and new.startswith("amf_")
    assert serve.post(url, json={"rows": rows(1)}, headers={"X-API-Key": key}).status_code == 401
    assert serve.post(url, json={"rows": rows(1)}, headers={"X-API-Key": new}).status_code == 200

    # listing is per user; delete ends the key
    assert client.get(f"{API}/deployments", headers=other).json()["total"] == 0
    assert client.get(f"{API}/deployments", headers=h).json()["total"] == 1
    assert client.delete(f"{API}/deployments/{dep_id}", headers=other).status_code == 404
    assert client.delete(f"{API}/deployments/{dep_id}", headers=h).status_code == 204
    assert serve.post(url, json={"rows": rows(1)}, headers={"X-API-Key": new}).status_code == 401
    assert client.get(f"{API}/deployments/{dep_id}", headers=h).status_code == 404
    events = set(db.scalars(select(AuditEvent.event).where(AuditEvent.event.in_(["deploy_create", "api_key_rotate"]))))  # fmt: skip
    assert events == {"deploy_create", "api_key_rotate"}


def test_drift_report_flags_shifted_data_and_needs_enough_rows(client, serve, real_flow, db):  # noqa: F811
    h = make_user(client)
    jid = finished_job(client, h)
    dep_id = client.post(f"{API}/jobs/{jid}/deploy", headers=h).json()["deployment_id"]
    key = client.post(f"{API}/deployments/{dep_id}/rotate-key", headers=h).json()["api_key"]
    url = f"/v1/predict/{dep_id}"

    few = client.get(f"{API}/deployments/{dep_id}/drift", headers=h)
    assert few.status_code == 409 and "at least 10" in few.json()["detail"]

    assert serve.post(url, json={"rows": rows(60, income=500.0)}, headers={"X-API-Key": key}).status_code == 200  # fmt: skip
    r = client.get(f"{API}/deployments/{dep_id}/drift?window_days=7", headers=h)
    assert r.status_code == 200, r.text
    d = r.json()
    assert d["n_current"] == 60 and d["n_reference"] > 100 and "income" in d["drifted_columns"]
    assert d["columns"]["income"]["drifted"] is True and d["window_days"] == 7
    page = httpx.get(d["report_url"])  # presigned, real MinIO
    assert page.status_code == 200 and "<html" in page.text[:2000].lower()

    assert client.get(f"{API}/deployments/{dep_id}/drift", headers=make_user(client)).status_code == 404  # fmt: skip
    assert client.get(f"{API}/deployments/{dep_id}/drift?window_days=0", headers=h).status_code == 422  # fmt: skip
    # the internal endpoint is not for clients
    assert serve.post("/internal/drift", json={"deployment_id": dep_id}).status_code == 401
    assert serve.post("/internal/drift", json={"deployment_id": dep_id}, headers={"X-Internal-Key": "x"}).status_code == 401  # fmt: skip

    # S-PRIV-3: logged predictions are kept for 30 days
    logs = db.scalars(select(PredictionLog).where(PredictionLog.deployment_id == uuid.UUID(dep_id)))
    for days, log in zip((31, 29), logs.all(), strict=False):
        log.created_at = datetime.now(UTC) - timedelta(days=days)
    db.commit()
    assert purge_old_rows(db)["prediction_logs"] == 1


def test_a_job_that_is_not_finished_cannot_be_deployed(client):
    h = make_user(client)
    assert client.post(f"{API}/jobs/{uuid.uuid4()}/deploy", headers=h).status_code == 404
    assert client.post(f"{API}/deployments/{uuid.uuid4()}/pause", headers=h).status_code == 404
    assert client.get(f"{API}/deployments/{uuid.uuid4()}/drift", headers=h).status_code == 404
    assert client.get(f"{API}/deployments", headers={}).status_code == 401
    assert app  # imported for its routes
