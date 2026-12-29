"""Needs `docker compose up -d` with a .env. Skipped when the stack is down."""

import subprocess

import boto3
import httpx
import pytest

pytestmark = pytest.mark.integration


def test_postgres_has_three_databases(settings):
    out = subprocess.run(
        ["docker", "compose", "exec", "-T", "postgres", "psql", "-U", "postgres", "-Atc",
         "select datname from pg_database"],
        capture_output=True, text=True, check=True,
    ).stdout.split()  # fmt: skip
    assert {settings.automl_db, "prefect", "mlflow"} <= set(out)


def test_minio_put_get(settings):
    s3 = boto3.client(
        "s3", endpoint_url="http://127.0.0.1:9000",
        aws_access_key_id=settings.s3_access_key, aws_secret_access_key=settings.s3_secret_key,
    )  # fmt: skip
    s3.put_object(Bucket="datasets", Key="_smoke.txt", Body=b"ok")
    assert s3.get_object(Bucket="datasets", Key="_smoke.txt")["Body"].read() == b"ok"
    s3.delete_object(Bucket="datasets", Key="_smoke.txt")


def test_mlflow_creates_experiment(settings):
    import uuid

    r = httpx.post(
        "http://127.0.0.1:5000/api/2.0/mlflow/experiments/create",
        json={"name": "_smoke_" + uuid.uuid4().hex}, timeout=10,
    )  # fmt: skip
    assert r.status_code == 200
    r = httpx.post(
        "http://127.0.0.1:5000/api/2.0/mlflow/experiments/delete", json=r.json(), timeout=10
    )
    assert r.status_code == 200


def test_prefect_health(settings):
    assert httpx.get("http://127.0.0.1:4200/api/health", timeout=5).status_code == 200


def test_api_ready(settings):
    r = httpx.get("http://127.0.0.1:8000/api/v1/ready", timeout=10)
    assert r.json() == {"status": "ready"}
