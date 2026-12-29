"""The real flow against the compose stack: Postgres (throwaway DB), MinIO, MLflow, Prefect server.
The flow runs in this process; Prefect shows it in the UI exactly like a worker run."""

import hashlib
import io
import os
import subprocess
import sys
import threading
import time
import uuid

import httpx
import pytest
from mlflow import MlflowClient
from prefect.settings import PREFECT_API_URL, temporary_settings
from sqlalchemy import select
from sqlalchemy.orm import Session
from tests.unit.core.test_packager import raw_frame

from automl_forge.core.job_config import JobConfig
from automl_forge.db.models import (
    Artifact,
    CleaningAction,
    Dataset,
    Export,
    Job,
    JobStage,
    ModelRun,
    User,
)
from automl_forge.orchestration import flows, store
from automl_forge.services.job_service import JobService, fail_dead_jobs
from automl_forge.storage.s3 import S3Storage

pytestmark = pytest.mark.integration
PREFECT = "http://127.0.0.1:4200/api"
MLFLOW = "http://127.0.0.1:5000"


@pytest.fixture(scope="module")
def env(settings, migrated_engine):
    try:
        httpx.get(f"{PREFECT}/health", timeout=3).raise_for_status()
    except httpx.HTTPError:
        pytest.skip("Prefect server not reachable on 127.0.0.1:4200")
    cfg = settings.model_copy(update={"mlflow_tracking_uri": MLFLOW})
    mp = pytest.MonkeyPatch()
    mp.setattr(store, "get_engine", lambda: migrated_engine)
    mp.setattr(flows, "get_settings", lambda: cfg)
    with temporary_settings({PREFECT_API_URL: PREFECT}):
        yield cfg
    mp.undo()


@pytest.fixture
def make_job(env, migrated_engine):
    s3 = S3Storage(env)
    keys: list[tuple[str, str]] = []

    def make(target="y", **cfg) -> uuid.UUID:
        with Session(migrated_engine) as db:
            user = User(email=f"{uuid.uuid4().hex[:8]}@Example.com", password_hash="x")
            db.add(user)
            db.flush()
            buf = io.BytesIO()
            raw_frame(n=240).to_parquet(buf, index=False)
            ds_id = uuid.uuid4()
            key = f"{user.id}/{ds_id}/data.parquet"
            s3.upload(env.s3_bucket_datasets, key, buf.getvalue())
            keys.append((env.s3_bucket_datasets, key))
            db.add(Dataset(id=ds_id, owner_id=user.id, name="d", original_filename="d.csv",
                           file_format="csv", size_bytes=1, sha256="0" * 64, raw_key="k",
                           parquet_key=key, n_rows=240))  # fmt: skip
            body = {"dataset_id": str(ds_id), "target": target, "preset": "quick",
                    "algorithms": ["logistic_regression", "decision_tree"],
                    "tuning": {"mode": "defaults_only"}, "evaluation": {"cv_folds": 3},
                    "explainability": {"enabled": True, "scope": "best", "local_samples": 0},
                    "output": {"report_formats": ["html"]}, **cfg}  # fmt: skip
            job = Job(owner_id=user.id, dataset_id=ds_id, name="flow test", task_type="binary",
                      target=target, metric="roc_auc",
                      config=JobConfig.model_validate(body).model_dump(mode="json"))  # fmt: skip
            db.add(job)
            db.commit()
            return job.id

    yield make
    with Session(migrated_engine) as db:  # remove what the flow put in MinIO
        for a in db.scalars(select(Artifact)):
            s3.delete(env.s3_bucket_artifacts, a.storage_key)
        for e in db.scalars(select(Export)):
            s3.delete(env.s3_bucket_exports, e.storage_key)
    for bucket, key in keys:
        s3.delete(bucket, key)


class Watcher(threading.Thread):
    """Samples the DB while the flow runs, to prove status is live, not written at the end."""

    def __init__(self, engine, job_id, on_train_running=None):
        super().__init__(daemon=True)
        self.engine, self.job_id, self.on_train = engine, job_id, on_train_running
        self.seen: list[tuple[str, str]] = []
        self.trials: set[int] = set()
        self.stop = threading.Event()

    def run(self):
        while not self.stop.is_set():
            with Session(self.engine) as db:
                for st in db.scalars(select(JobStage).where(JobStage.job_id == self.job_id)):
                    if (st.stage, st.status) not in self.seen:
                        self.seen.append((st.stage, st.status))
                        if (st.stage, st.status) == ("train", "running") and self.on_train:
                            self.on_train()
                self.trials |= {r.trials_done for r in db.scalars(
                    select(ModelRun).where(ModelRun.job_id == self.job_id))}  # fmt: skip
            time.sleep(0.1)


def run_flow(engine, job_id, on_train_running=None):
    w = Watcher(engine, job_id, on_train_running)
    w.start()
    try:
        state = flows.automl_flow(str(job_id), return_state=True)
    finally:
        w.stop.set()
        w.join()
    return state, w


def test_a_flow_run_goes_end_to_end_with_live_status_in_the_db(env, make_job, migrated_engine):
    job_id = make_job()
    state, w = run_flow(migrated_engine, job_id)
    assert state.is_completed() and state.result() == "succeeded"
    with Session(migrated_engine) as db:
        job = db.get(Job, job_id)
        assert job.status == "succeeded" and job.started_at and job.finished_at
        assert job.duration_seconds > 0 and job.best_score is not None and job.error is None
        stages = {s.stage: s for s in db.scalars(select(JobStage).where(JobStage.job_id == job_id))}
        assert len(stages) == 10
        assert [s.status for s in sorted(stages.values(), key=lambda s: s.order_index)] == ["succeeded"] * 10  # fmt: skip
        assert all(s.started_at and s.finished_at for s in stages.values())
        runs = {
            r.algorithm_key: r
            for r in db.scalars(select(ModelRun).where(ModelRun.job_id == job_id))
        }
        assert set(runs) == {"logistic_regression", "decision_tree"}
        assert sorted(r.rank for r in runs.values()) == [1, 2]
        assert all(r.status == "succeeded" and r.cv_mean and r.test_score for r in runs.values())
        assert job.best_model_run_id == next(r.id for r in runs.values() if r.rank == 1)
        assert db.scalars(select(CleaningAction).where(CleaningAction.job_id == job_id)).first()
        arts = list(db.scalars(select(Artifact).where(Artifact.job_id == job_id)))
        kinds = {a.kind for a in arts}
        assert {"profile_json", "eda_html", "cleaned_csv", "resolved_plan", "leaderboard", "model",
                "plot", "shap", "report_html", "model_card"} <= kinds  # fmt: skip
        s3 = S3Storage(env)
        assert all(s3.exists(env.s3_bucket_artifacts, a.storage_key) for a in arts)
        export = db.get(Export, job_id)
        assert export.self_test_passed
        zip_bytes = s3.download(env.s3_bucket_exports, export.storage_key)
        assert hashlib.sha256(zip_bytes).hexdigest() == export.sha256 and export.size_bytes == len(zip_bytes)  # fmt: skip
        assert job.mlflow_experiment_id
    # the status was visible while the job ran, in order, not only at the end
    assert ("load", "succeeded") in w.seen and ("train", "running") in w.seen
    assert w.seen.index(("train", "running")) < w.seen.index(("package", "succeeded"))
    assert max(w.trials) >= 1
    runs_in_mlflow = MlflowClient(MLFLOW).search_runs(
        [MlflowClient(MLFLOW).get_experiment_by_name(f"job-{job_id}").experiment_id]
    )
    assert len(runs_in_mlflow) >= 2  # one parent run per algorithm


def test_cancel_requested_in_the_db_stops_a_running_job(env, make_job, migrated_engine):
    job_id = make_job(
        tuning={"mode": "optuna", "budget_minutes": 5, "max_trials_per_algorithm": 200}
    )

    def cancel():
        with Session(migrated_engine) as db:
            db.get(Job, job_id).cancel_requested = True
            db.commit()

    t0 = time.monotonic()
    state, _ = run_flow(migrated_engine, job_id, on_train_running=cancel)
    elapsed = time.monotonic() - t0
    assert state.type.value == "CANCELLED"
    with Session(migrated_engine) as db:
        job = db.get(Job, job_id)
        assert job.status == "cancelled" and job.finished_at
        st = {
            s.stage: s.status for s in db.scalars(select(JobStage).where(JobStage.job_id == job_id))
        }
        assert st["train"] == "failed" and st["package"] == "skipped"
        assert not any(r.status in ("pending", "running") for r in
                       db.scalars(select(ModelRun).where(ModelRun.job_id == job_id)))  # fmt: skip
    assert elapsed < 90  # cancel is noticed within seconds; the rest is the stages before train


def stages_of(db, job_id):
    rows = db.scalars(select(JobStage).where(JobStage.job_id == job_id))
    return {s.stage: s.status for s in rows}


def test_a_job_whose_worker_was_killed_fails_and_a_living_one_is_left_alone(
    make_job, migrated_engine
):
    job_id, url = make_job(), migrated_engine.url
    code = """if True:
        import sys, time
        from automl_forge.orchestration.store import DbStore
        s = DbStore(sys.argv[1])
        with s.working():
            s.init_stages(), s.start(), s.stage_start("load"), print("up", flush=True)
            time.sleep(600)
    """
    env = {"POSTGRES_HOST": url.host, "POSTGRES_PORT": str(url.port), "AUTOML_DB": url.database,
           "AUTOML_DB_USER": url.username, "AUTOML_DB_PASSWORD": url.password}  # fmt: skip
    worker = subprocess.Popen(
        [sys.executable, "-c", code, str(job_id)],
        env={**os.environ, **env}, stdout=subprocess.PIPE, text=True,
    )  # fmt: skip
    try:
        assert worker.stdout.readline().strip() == "up"
        with Session(migrated_engine) as db:
            fail_dead_jobs(db)
            assert db.get(Job, job_id).status == "running"  # busy, however long it takes
            worker.kill()
            worker.wait(timeout=30)
            deadline = time.monotonic() + 30
            while db.get(Job, job_id, populate_existing=True).status == "running":
                assert time.monotonic() < deadline, "the dead worker was never noticed"
                fail_dead_jobs(db)
            job = db.get(Job, job_id)
            assert job.status == "failed" and "worker stopped" in job.error and job.finished_at
            st = stages_of(db, job_id)
            assert st["load"] == "failed" and set(list(st.values())[1:]) == {"skipped"}
    finally:
        worker.kill()


def test_a_run_whose_job_was_cancelled_or_deleted_in_the_queue_does_nothing(
    env, make_job, migrated_engine
):
    cancelled, deleted = make_job(), make_job()
    with Session(migrated_engine, expire_on_commit=False) as db:
        jobs = JobService(db, env, S3Storage(env))
        for job_id in (cancelled, deleted):
            owner = db.get(User, db.get(Job, job_id).owner_id)
            assert jobs.cancel(owner, job_id, None, None).status == "cancelled"
        jobs.delete(owner, deleted, None, None)
    for job_id in (cancelled, deleted):
        assert run_flow(migrated_engine, job_id)[0].type.value == "CANCELLED"
    with Session(migrated_engine) as db:
        assert db.get(Job, cancelled).status == "cancelled" and db.get(Job, deleted) is None
        assert db.get(Job, cancelled).started_at is None


def test_a_bad_target_fails_the_job_with_a_message_and_skips_the_rest(
    env, make_job, migrated_engine
):
    job_id = make_job(target="nope")
    state, _ = run_flow(migrated_engine, job_id)
    assert state.is_failed()
    with Session(migrated_engine) as db:
        job = db.get(Job, job_id)
        assert job.status == "failed" and "nope" in job.error
        st = {
            s.stage: s.status for s in db.scalars(select(JobStage).where(JobStage.job_id == job_id))
        }
        assert st["load"] == "failed" and set(list(st.values())[1:]) == {"skipped"}
        assert db.get(Export, job_id) is None
