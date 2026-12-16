"""Needs `docker compose up -d` with a .env. Skipped when the stack is down."""

import subprocess
from pathlib import Path

import boto3
import httpx
import pytest

pytestmark = pytest.mark.integration


def _env() -> dict[str, str]:
    out = {}
    for line in Path(".env").read_text().splitlines():
        if "=" in line and not line.startswith("#"):
            k, v = line.split("=", 1)
            out[k] = v.split("  #")[0].strip()
    return out


@pytest.fixture(scope="module")
def env():
    try:
        httpx.get("http://localhost:8000/api/v1/health", timeout=3)
        return _env()
    except (httpx.HTTPError, OSError):
        pytest.skip("compose stack not running")


def test_postgres_has_three_databases(env):
    out = subprocess.run(
        [
            "docker",
            "compose",
            "exec",
            "-T",
            "postgres",
            "psql",
            "-U",
            "postgres",
            "-Atc",
            "select datname from pg_database",
        ],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.split()
    assert {env["AUTOML_DB"], "prefect", "mlflow"} <= set(out)


def test_minio_put_get(env):
    s3 = boto3.client(
        "s3",
        endpoint_url="http://localhost:9000",
        aws_access_key_id=env["S3_ACCESS_KEY"],
        aws_secret_access_key=env["S3_SECRET_KEY"],
    )
    s3.put_object(Bucket="datasets", Key="_smoke.txt", Body=b"ok")
    assert s3.get_object(Bucket="datasets", Key="_smoke.txt")["Body"].read() == b"ok"
    s3.delete_object(Bucket="datasets", Key="_smoke.txt")


def test_mlflow_creates_experiment(env):
    r = httpx.post(
        "http://localhost:5000/api/2.0/mlflow/experiments/create",
        json={"name": "_smoke_" + __import__("uuid").uuid4().hex},
        timeout=10,
    )
    assert r.status_code == 200


def test_prefect_health(env):
    assert httpx.get("http://localhost:4200/api/health", timeout=5).status_code == 200
