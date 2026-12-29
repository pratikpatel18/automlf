"""Jobs, results and download over the real app, a throwaway DB and the compose MinIO.

Queuing is replaced by a fake `submit` (it records the call); the end-to-end test makes the fake
run the real flow in a thread, so "create via API -> poll -> download" is the real code path."""

import contextvars
import hashlib
import io
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor

import httpx
import pytest
from prefect.settings import PREFECT_API_URL, temporary_settings
from sqlalchemy import select, update
from tests.unit.core.test_packager import raw_frame

from automl_forge.db.models import Artifact, AuditEvent, Dataset, Export, Job, JobStage
from automl_forge.orchestration import flows, store
from automl_forge.orchestration import submit as submit_mod
from automl_forge.services.job_plan_service import JobPlanService
from automl_forge.storage.s3 import S3Storage

pytestmark = pytest.mark.integration
PASSWORD = "a-long-enough-pass"
PREFECT = "http://127.0.0.1:4200/api"
API = "/api/v1"
CONFIG = {
    "target": "y", "preset": "quick", "algorithms": ["logistic_regression", "decision_tree"],
    "tuning": {"mode": "defaults_only"}, "evaluation": {"cv_folds": 3},
    "explainability": {"enabled": True, "scope": "best", "local_samples": 0},
    "output": {"report_formats": ["html"]},
}  # fmt: skip


def login(client):
    email = f"{uuid.uuid4().hex[:10]}@example.com"
    client.post(f"{API}/auth/register", json={"email": email, "password": PASSWORD})
    tokens = client.post(f"{API}/auth/login", json={"email": email, "password": PASSWORD}).json()
    return {"Authorization": f"Bearer {tokens['access_token']}"}


@pytest.fixture
def user(client):
    return login(client)


@pytest.fixture
def other(client):
    return login(client)


@pytest.fixture(autouse=True)
def _remove_stored_objects(db, settings):
    yield
    s3 = S3Storage(settings)
    for ds in db.scalars(select(Dataset)):
        s3.delete(settings.s3_bucket_datasets, ds.raw_key)
        s3.delete(settings.s3_bucket_datasets, ds.parquet_key)
    for a in db.scalars(select(Artifact)):
        s3.delete(settings.s3_bucket_artifacts, a.storage_key)
    for e in db.scalars(select(Export)):
        s3.delete(settings.s3_bucket_exports, e.storage_key)


@pytest.fixture
def dataset(client, user):
    buf = io.StringIO()
    raw_frame(n=240).to_csv(buf, index=False)
    r = client.post(
        f"{API}/datasets", headers=user, files={"file": ("d.csv", buf.getvalue().encode())}
    )
    assert r.status_code == 201, r.text
    return r.json()["id"]


@pytest.fixture
def queue(monkeypatch):
    """Fake submit: records job ids, sets a prefect id, can be told to fail."""
    calls: list[uuid.UUID] = []
    fail = {"on": False}

    def fake(session, job_id):
        if fail["on"]:
            raise ConnectionError("prefect is down")
        calls.append(job_id)
        run_id = uuid.uuid4()
        session.execute(update(Job).where(Job.id == job_id).values(prefect_flow_run_id=run_id))
        return run_id

    monkeypatch.setattr(submit_mod, "submit", fake)
    fake.calls, fake.fail = calls, fail  # type: ignore[attr-defined]
    return fake


def create(client, headers, dataset_id, **over):
    return client.post(
        f"{API}/jobs", headers=headers, json={"dataset_id": dataset_id, **CONFIG, **over}
    )


def test_every_endpoint_requires_auth(client):
    j = uuid.uuid4()
    paths = [("post", ""), ("get", ""), ("get", f"/{j}"), ("get", f"/{j}/status"),
             ("post", f"/{j}/cancel"), ("post", f"/{j}/rerun"), ("delete", f"/{j}"),
             *[("get", f"/{j}/{p}") for p in ("profile", "eda", "cleaning-log", "plan",
               "leaderboard", "evaluation/x", "explainability", "report", "artifacts", "download")]]  # fmt: skip
    for method, path in paths:
        assert getattr(client, method)(f"{API}/jobs{path}").status_code == 401, (method, path)


# --- create: validation, quota, queue failure -----------------------------------------------------
def test_create_returns_202_and_a_queued_job_with_ten_pending_stages(client, user, dataset, queue):
    r = create(client, user, dataset)
    assert r.status_code == 202, r.text
    body = r.json()
    assert body["status"] == "queued" and body["preset"] == "quick" and body["prefect_flow_run_id"]
    assert queue.calls == [uuid.UUID(body["id"])]
    st = client.get(f"{API}/jobs/{body['id']}/status", headers=user).json()
    assert [s["stage"] for s in st["stages"]][:2] == ["load", "profile"] and len(st["stages"]) == 10
    assert {s["status"] for s in st["stages"]} == {"pending"} and st["models"] == []
    job = client.get(f"{API}/jobs/{body['id']}", headers=user).json()
    assert job["task_type"] == "binary" and job["metric"] and job["config"]["target"] == "y"


def test_validation_errors_are_422_with_rule_ids_and_nothing_is_queued(
    client, user, dataset, queue
):
    r = create(client, user, dataset, target="no_such_column")
    assert r.status_code == 422 and r.json()["errors"][0]["rule"] == "V-01"
    assert create(client, user, dataset, bogus=1).status_code == 422  # extra fields are refused
    assert client.post(f"{API}/jobs", headers=user, json={"target": "y"}).status_code == 422
    assert queue.calls == []
    assert client.get(f"{API}/jobs", headers=user).json()["total"] == 0


def test_quota_v16_counts_only_queued_and_running_jobs(client, user, dataset, queue, db):
    first = create(client, user, dataset).json()["id"]
    assert create(client, user, dataset).status_code == 202
    r = create(client, user, dataset)
    assert r.status_code == 422 and r.json()["errors"][0]["rule"] == "V-16"
    db.execute(update(Job).where(Job.id == first).values(status="cancelled"))
    db.commit()
    assert create(client, user, dataset).status_code == 202  # a finished job frees a slot


def test_two_requests_at_the_same_time_cannot_pass_the_limit(
    client, user, dataset, queue, monkeypatch
):
    create(client, user, dataset)  # one slot left
    both, real = threading.Barrier(2, timeout=60), JobPlanService.plan

    def plan(self, owner, config):  # both have passed the first check when either goes on
        out = real(self, owner, config)
        both.wait()
        return out

    monkeypatch.setattr(JobPlanService, "plan", plan)
    with ThreadPoolExecutor(2) as pool:
        codes = list(pool.map(lambda _: create(client, user, dataset).status_code, range(2)))
    assert sorted(codes) == [202, 422]


def test_a_queue_failure_is_503_and_leaves_no_job_behind(client, user, dataset, queue):
    queue.fail["on"] = True
    r = create(client, user, dataset)
    assert r.status_code == 503 and "prefect" not in r.text.lower()
    assert client.get(f"{API}/jobs", headers=user).json()["total"] == 0


def test_a_failed_prefect_import_is_503_and_leaves_no_job_behind(
    client, user, dataset, monkeypatch
):
    """Prefect fails at import when its home folder is not writable (a read-only container)."""
    import sys

    monkeypatch.setitem(sys.modules, "automl_forge.orchestration.submit", None)  # import -> error
    r = create(client, user, dataset)
    assert r.status_code == 503
    assert client.get(f"{API}/jobs", headers=user).json()["total"] == 0


# --- IDOR -----------------------------------------------------------------------------------------
def test_another_users_job_and_dataset_are_404_everywhere(client, user, other, dataset, queue):
    jid = create(client, user, dataset).json()["id"]
    assert create(client, other, dataset).status_code == 404  # someone else's dataset
    for method, path in [("get", ""), ("get", "/status"), ("post", "/cancel"), ("post", "/rerun"),
                         ("delete", ""), *[("get", f"/{p}") for p in ("profile", "eda",
                          "cleaning-log", "plan", "leaderboard", "evaluation/x", "explainability",
                          "report", "artifacts", "download")]]:  # fmt: skip
        r = getattr(client, method)(f"{API}/jobs/{jid}{path}", headers=other)
        assert r.status_code == 404, (method, path, r.status_code)
    assert client.get(f"{API}/jobs", headers=other).json()["total"] == 0


# --- list, cancel, rerun, delete, 409s ------------------------------------------------------------
def test_list_filters_by_status_and_dataset(client, user, dataset, queue, db):
    a = create(client, user, dataset).json()["id"]
    db.execute(update(Job).where(Job.id == a).values(status="failed"))
    db.commit()
    create(client, user, dataset)
    assert client.get(f"{API}/jobs", headers=user).json()["total"] == 2
    q = client.get(f"{API}/jobs?status=queued", headers=user).json()
    assert q["total"] == 1 and q["items"][0]["status"] == "queued"
    assert client.get(f"{API}/jobs?dataset_id={uuid.uuid4()}", headers=user).json()["total"] == 0
    assert client.get(f"{API}/jobs?status=bogus", headers=user).status_code == 422


def test_a_queued_job_is_cancelled_at_once_even_if_no_worker_is_up(
    client, user, dataset, queue, db
):
    jid = create(client, user, dataset).json()["id"]
    r = client.post(f"{API}/jobs/{jid}/cancel", headers=user)
    assert r.status_code == 202 and r.json()["status"] == "cancelled"
    st = client.get(f"{API}/jobs/{jid}/status", headers=user).json()
    assert {s["status"] for s in st["stages"]} == {"skipped"}
    assert client.post(f"{API}/jobs/{jid}/cancel", headers=user).status_code == 409


def test_a_running_job_is_asked_to_stop_and_a_dead_one_gives_its_slot_back(
    client, user, dataset, queue, db, settings, migrated_engine, monkeypatch
):
    monkeypatch.setattr(store, "get_engine", lambda: migrated_engine)
    jid = create(client, user, dataset).json()["id"]
    create(client, user, dataset)
    run = store.DbStore(jid, settings)
    with run.working():
        run.start()
        r = client.post(f"{API}/jobs/{jid}/cancel", headers=user)
        assert r.status_code == 202 and r.json()["status"] == "running"
        assert run.is_cancelled()
        assert create(client, user, dataset).status_code == 422  # V-16: both slots are taken
    # the worker is gone without a word, and this one had been asked to stop
    assert create(client, user, dataset).status_code == 202
    assert client.get(f"{API}/jobs/{jid}", headers=user).json()["status"] == "cancelled"
    run.finish("succeeded")  # a run that was given up cannot bring the job back
    assert client.get(f"{API}/jobs/{jid}", headers=user).json()["status"] == "cancelled"
    events = db.scalars(select(AuditEvent.event)).all()
    assert "job_create" in events and "job_cancel" in events


def test_results_and_download_are_409_while_the_job_is_active(client, user, dataset, queue):
    jid = create(client, user, dataset).json()["id"]
    for p in (
        "leaderboard",
        "evaluation/logistic_regression",
        "explainability",
        "report",
        "download",
    ):
        assert client.get(f"{API}/jobs/{jid}/{p}", headers=user).status_code == 409, p
    for p in ("profile", "eda", "plan"):  # not produced yet
        assert client.get(f"{API}/jobs/{jid}/{p}", headers=user).status_code == 409, p
    assert client.get(f"{API}/jobs/{jid}/cleaning-log", headers=user).json() == []
    assert client.get(f"{API}/jobs/{jid}/artifacts", headers=user).json() == []
    assert client.delete(f"{API}/jobs/{jid}", headers=user).status_code == 409


def test_rerun_copies_the_config_and_delete_removes_the_job(client, user, dataset, queue, db):
    a = create(client, user, dataset).json()["id"]
    db.execute(update(Job).where(Job.id == uuid.UUID(a)).values(status="failed"))
    db.commit()
    r = client.post(f"{API}/jobs/{a}/rerun", headers=user)
    assert r.status_code == 202 and r.json()["id"] != a
    old = client.get(f"{API}/jobs/{a}", headers=user).json()
    new = client.get(f"{API}/jobs/{r.json()['id']}", headers=user).json()
    assert old["config"] == new["config"] and old["name"] == new["name"]
    assert client.delete(f"{API}/jobs/{a}", headers=user).status_code == 204
    assert client.get(f"{API}/jobs/{a}", headers=user).status_code == 404
    assert db.scalars(select(JobStage).where(JobStage.job_id == uuid.UUID(a))).all() == []


# --- end to end -----------------------------------------------------------------------------------
@pytest.fixture
def real_flow(settings, migrated_engine, monkeypatch):
    try:
        httpx.get(f"{PREFECT}/health", timeout=3).raise_for_status()
    except httpx.HTTPError:
        pytest.skip("Prefect server not reachable on 127.0.0.1:4200")
    cfg = settings.model_copy(update={"mlflow_tracking_uri": "http://127.0.0.1:5000"})
    monkeypatch.setattr(store, "get_engine", lambda: migrated_engine)
    monkeypatch.setattr(flows, "get_settings", lambda: cfg)
    with temporary_settings({PREFECT_API_URL: PREFECT}):
        ctx = contextvars.copy_context()  # the request thread must see the Prefect settings
        threads: list[threading.Thread] = []

        def fake(session, job_id):
            t = threading.Thread(target=ctx.run, args=(flows.automl_flow, str(job_id)), daemon=True)
            t.start()
            threads.append(t)
            return uuid.uuid4()

        monkeypatch.setattr(submit_mod, "submit", fake)
        yield
        for t in threads:
            t.join(timeout=60)


def test_create_poll_results_and_download_the_zip(client, user, dataset, real_flow, db, settings):
    jid = create(client, user, dataset).json()["id"]
    deadline, seen = time.time() + 300, set()
    while time.time() < deadline:
        st = client.get(f"{API}/jobs/{jid}/status", headers=user).json()
        seen.add(st["status"])
        if st["status"] not in ("queued", "running"):
            break
        time.sleep(1)
    assert st["status"] == "succeeded", st
    assert all(s["status"] == "succeeded" for s in st["stages"]) and len(st["models"]) == 2
    assert st["elapsed_seconds"] > 0

    get = lambda p, **kw: client.get(f"{API}/jobs/{jid}/{p}", headers=user, **kw)  # noqa: E731
    lb = get("leaderboard").json()
    assert lb["items"][0]["rank"] == 1 and lb["baseline"]["algorithm_key"] == "dummy"
    best = lb["items"][0]["algorithm_key"]
    ev = get(f"evaluation/{best}").json()
    assert ev["test_score"] is not None and ev["plots"]  # Plotly JSON, parsed
    assert get("evaluation/xgboost").status_code == 404  # never trained in this job
    ex = get("explainability").json()  # default: the best model
    assert ex["algorithm"] == best and ex["top_features"] and ex["plots"]
    assert get(f"explainability?algorithm_key={best}").status_code == 200
    assert get("profile").json() and get("eda").json() and get("plan").json()
    log = get("cleaning-log").json()
    assert log and [e["seq"] for e in log] == sorted(e["seq"] for e in log)
    kinds = {a["kind"] for a in get("artifacts").json()}
    assert {"profile_json", "leaderboard", "report_html", "model_card"} <= kinds
    assert "storage_key" not in get("artifacts").json()[0]

    rep = get("report?format=html").json()
    assert httpx.get(rep["url"]).status_code == 200
    assert get("report?format=pdf").status_code == 404  # only html was requested
    assert get("report?format=exe").status_code == 422

    d = get("download").json()
    zipped = httpx.get(d["url"])
    assert zipped.status_code == 200 and len(zipped.content) == d["size_bytes"]
    assert hashlib.sha256(zipped.content).hexdigest() == d["sha256"]
    get("download")
    db.expire_all()
    assert db.get(Export, uuid.UUID(jid)).download_count == 2
    assert (
        db.scalars(select(AuditEvent).where(AuditEvent.event == "export_download")).all().__len__()
        == 2
    )

    assert client.delete(f"{API}/jobs/{jid}", headers=user).status_code == 204
    assert httpx.get(d["url"]).status_code == 404  # the ZIP is gone from MinIO too


def test_deleting_a_dataset_deletes_its_finished_jobs_and_cancels_active_ones(
    client, user, dataset, queue, db
):
    done = create(client, user, dataset).json()["id"]
    active = create(client, user, dataset).json()["id"]
    db.execute(update(Job).where(Job.id == uuid.UUID(done)).values(status="failed"))
    db.commit()
    assert client.delete(f"{API}/datasets/{dataset}", headers=user).status_code == 204
    assert client.get(f"{API}/jobs/{done}", headers=user).status_code == 404
    assert db.get(Job, uuid.UUID(active), populate_existing=True).cancel_requested is True
    assert client.delete(f"{API}/datasets/{dataset}", headers=user).status_code == 404
