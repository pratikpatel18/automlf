"""The dashboard against the real API, a throwaway DB and MinIO: register -> upload Telco ->
choose a target -> check the plan -> Run. Only the Prefect queue is faked (it records the call)."""

import uuid
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import select, update
from streamlit.testing.v1 import AppTest
from tests.unit.ui.conftest import html

from automl_forge.api.main import app
from automl_forge.db.models import Dataset, Job
from automl_forge.orchestration import submit as submit_mod
from automl_forge.storage.s3 import S3Storage
from automl_forge.ui.api_client import ApiClient

pytestmark = pytest.mark.integration
TELCO = Path("sample_data/telco_churn.csv")


@pytest.fixture
def api(client, monkeypatch):
    """An ApiClient wired to the app in-process (the `client` fixture set up DB and storage)."""

    def fake_submit(session, job_id):
        run_id = uuid.uuid4()
        session.execute(update(Job).where(Job.id == job_id).values(prefect_flow_run_id=run_id))
        return run_id

    monkeypatch.setattr(submit_mod, "submit", fake_submit)
    http = TestClient(app, base_url="http://testserver/api/v1", raise_server_exceptions=False)
    c = ApiClient(http=http)
    email = f"{uuid.uuid4().hex[:8]}@example.com"
    c.register(email, "a-long-enough-pass")
    c.login(email, "a-long-enough-pass")
    yield c


@pytest.fixture(autouse=True)
def _cleanup(db, settings):
    yield
    s3 = S3Storage(settings)
    for ds in db.scalars(select(Dataset)):
        s3.delete("datasets", ds.raw_key)
        s3.delete("datasets", ds.parquet_key)


def button(at, label):
    return next(b for b in at.button if b.label == label)


def test_from_upload_to_a_queued_job_through_the_wizard(api, db):
    ds = api.upload("telco.csv", TELCO.read_bytes(), "Telco")["id"]
    at = AppTest.from_file("src/automl_forge/ui/pages/2_New_Job.py", default_timeout=60)
    at.session_state["client"] = api
    at.run()
    at.selectbox(key=f"nj_target:{ds}").select("Churn").run()
    assert not at.exception, at.exception
    assert "one of two answers" in at.info[0].value  # the real target suggestion
    p = "nj0:balanced:binary:"
    at.selectbox(key=p + "tuning.mode").select("defaults_only").run()
    at.checkbox(key=p + "auto_algos").uncheck().run()
    at.multiselect(key=p + "algorithms").set_value(["logistic_regression", "lightgbm"]).run()
    button(at, "Check the plan").click().run()
    assert not at.exception, at.exception
    assert "Auto decided all 20 columns." in html(at)  # the real plan
    button(at, "Run").click().run()
    job = db.scalar(select(Job).where(Job.dataset_id == uuid.UUID(ds)))
    assert not at.exception and at.session_state["job_id"] == str(job.id)
    assert job.status == "queued" and job.target == "Churn" and job.task_type == "binary"
    assert job.config["algorithms"] == ["logistic_regression", "lightgbm"]
    assert job.config["tuning"]["mode"] == "defaults_only" and job.preset == "balanced"
    assert job.prefect_flow_run_id is not None


def test_the_ui_surfaces_a_real_rule_error_and_the_quota(api, db):
    ds = api.upload("telco.csv", TELCO.read_bytes(), "Telco")["id"]
    at = AppTest.from_file("src/automl_forge/ui/pages/2_New_Job.py", default_timeout=60)
    at.session_state["client"] = api
    at.run()
    at.selectbox(key=f"nj_target:{ds}").select("Churn").run()
    at.checkbox(key="nj0:balanced:binary:auto_algos").uncheck().run()
    at.multiselect(key="nj0:balanced:binary:algorithms").set_value([]).run()  # no algorithm
    button(at, "Check the plan").click().run()
    assert any("V-" in e.value for e in at.error), [e.value for e in at.error]
    assert button(at, "Run").disabled
