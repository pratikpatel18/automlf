"""S-PRIV-1 / S-PRIV-3: deleted data is really removed, old rows expire."""

import io
import uuid
from datetime import UTC, datetime, timedelta

import pytest
from mlflow import MlflowClient
from sqlalchemy import select, text

from automl_forge.db.models import AuditEvent, Dataset, Job, RefreshToken
from automl_forge.services.cleanup_service import (
    purge_deleted_datasets,
    purge_mlflow,
    purge_old_rows,
)
from automl_forge.storage.s3 import S3Storage

pytestmark = pytest.mark.integration
PASSWORD = "a-long-enough-pass"
CSV = b"id,age,city\n1,30,Paris\n2,,Rome\n3,41,Oslo\n"


def _user(client):
    email = f"{uuid.uuid4().hex[:10]}@example.com"
    client.post("/api/v1/auth/register", json={"email": email, "password": PASSWORD})
    tok = client.post("/api/v1/auth/login", json={"email": email, "password": PASSWORD}).json()
    return {"Authorization": f"Bearer {tok['access_token']}"}


def test_a_deleted_dataset_loses_its_objects_and_its_row(client, db, settings):
    h = _user(client)
    ds_id = client.post("/api/v1/datasets", headers=h, files={"file": ("d.csv", io.BytesIO(CSV))}).json()["id"]  # fmt: skip
    s3 = S3Storage(settings)
    ds = db.get(Dataset, uuid.UUID(ds_id))
    keys = [k for k in (ds.raw_key, ds.parquet_key) if k]
    assert keys and all(s3.exists(settings.s3_bucket_datasets, k) for k in keys)

    assert purge_deleted_datasets(db, settings, s3) == 0  # still active: untouched
    client.delete(f"/api/v1/datasets/{ds_id}", headers=h)
    assert all(s3.exists(settings.s3_bucket_datasets, k) for k in keys)  # soft delete keeps them
    assert purge_deleted_datasets(db, settings, s3) == 1
    assert not any(s3.exists(settings.s3_bucket_datasets, k) for k in keys)  # S-PRIV-1
    db.expire_all()
    assert db.get(Dataset, uuid.UUID(ds_id)) is None
    assert purge_deleted_datasets(db, settings, s3) == 0  # idempotent


def test_a_failing_storage_delete_keeps_the_row_for_the_next_run(client, db, settings):
    h = _user(client)
    ds_id = client.post("/api/v1/datasets", headers=h, files={"file": ("d.csv", io.BytesIO(CSV))}).json()["id"]  # fmt: skip
    client.delete(f"/api/v1/datasets/{ds_id}", headers=h)

    class Broken(S3Storage):
        def delete(self, bucket, key):
            raise OSError("minio down")

    assert purge_deleted_datasets(db, settings, Broken(settings)) == 0
    db.expire_all()
    assert db.get(Dataset, uuid.UUID(ds_id)) is not None  # not forgotten
    assert purge_deleted_datasets(db, settings, S3Storage(settings)) == 1


@pytest.mark.parametrize("deleted", ["job", "dataset"])
def test_a_deleted_job_leaves_nothing_in_storage_or_mlflow(client, db, settings, tmp_path, deleted):
    h = _user(client)
    # MLflow is a folder here: the compose one holds the developer's own jobs
    cfg = settings.model_copy(update={"mlflow_tracking_uri": (tmp_path / "mlruns").as_uri()})
    s3, mlflow = S3Storage(settings), MlflowClient(cfg.mlflow_tracking_uri)

    def make_job():
        ds_id = client.post("/api/v1/datasets", headers=h, files={"file": ("d.csv", io.BytesIO(CSV))}).json()["id"]  # fmt: skip
        ds = db.get(Dataset, uuid.UUID(ds_id))
        job = Job(owner_id=ds.owner_id, dataset_id=ds.id, name="j", config={}, status="succeeded",
                  task_type="binary", target="y", metric="f1")  # fmt: skip
        db.add(job)
        db.commit()
        exp = mlflow.create_experiment(f"job-{job.id}")
        mlflow.create_registered_model(f"job-{job.id}-best")
        files = [
            (settings.s3_bucket_mlflow, f"{exp}/run/artifacts/model/model.pkl"),
            # drift reports have no row in `artifacts`
            (settings.s3_bucket_artifacts, f"{ds.owner_id}/{job.id}/deployments/d/drift.html"),
        ]
        for bucket, key in files:
            s3.upload(bucket, key, b"x")
        return ds, job.id, exp, files

    ds, job_id, exp, files = make_job()
    _, _, other_exp, other_files = make_job()
    if deleted == "job":
        assert client.delete(f"/api/v1/jobs/{job_id}", headers=h).status_code == 204
    else:  # the dataset was deleted while the job was still running
        ds.status = "deleted"
        db.commit()
        assert purge_deleted_datasets(db, settings, s3) == 1
    assert (purge_mlflow(db, cfg, s3), purge_mlflow(db, cfg, s3)) == (1, 0)
    assert not any(s3.exists(*f) for f in files)
    assert mlflow.get_experiment(exp).lifecycle_stage == "deleted"
    assert len(mlflow.search_registered_models()) == 1  # the other job keeps everything
    assert mlflow.get_experiment(other_exp).lifecycle_stage == "active"
    assert all(s3.exists(*f) for f in other_files)
    for f in other_files:
        s3.delete(*f)


def test_audit_events_older_than_180_days_and_stale_tokens_are_purged(client, db):
    h = _user(client)
    uid = client.get("/api/v1/auth/me", headers=h).json()["id"]
    now = datetime.now(UTC)
    old, fresh = now - timedelta(days=181), now - timedelta(days=179)
    db.add_all([
        AuditEvent(user_id=uid, event="old_one", created_at=old),
        AuditEvent(user_id=uid, event="fresh_one", created_at=fresh),
    ])  # fmt: skip
    db.add_all([
        RefreshToken(user_id=uid, token_hash="a" * 64, expires_at=now - timedelta(days=8)),
        RefreshToken(user_id=uid, token_hash="b" * 64, expires_at=now + timedelta(days=1),
                     revoked_at=now - timedelta(days=8)),
        RefreshToken(user_id=uid, token_hash="c" * 64, expires_at=now - timedelta(days=2)),
    ])  # fmt: skip
    db.commit()
    out = purge_old_rows(db)
    assert out["audit_events"] >= 1 and out["refresh_tokens"] >= 2
    events = set(db.scalars(select(AuditEvent.event).where(AuditEvent.event.like("%_one"))))
    assert events == {"fresh_one"}
    left = set(db.scalars(select(RefreshToken.token_hash).where(RefreshToken.token_hash.in_(["a" * 64, "b" * 64, "c" * 64]))))  # fmt: skip
    assert left == {"c" * 64}  # expired only 2 days ago: kept for 7
    db.execute(text("select 1"))
