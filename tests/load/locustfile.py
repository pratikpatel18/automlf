"""Light load test (TESTING.md §3): 20 concurrent users on the API, each with their own account.

    python -m tests.load.make_users 20 > tokens.txt      # sign-ups are limited to 10/min per IP
    LOAD_TOKENS=tokens.txt locust -f tests/load/locustfile.py --host http://localhost:8000 \
        --headless -u 20 -r 5 -t 90s

On Windows, run locust inside the compose network instead: Docker Desktop's port forwarding
resets some parallel uploads from the host (5-11 of 20 here; 0 from inside the network):

    docker run --rm --network automl-forge_default -e LOAD_TOKENS=/lt/tokens.txt -v "$PWD:/repo:ro" \
        -v "$PWD/lt:/lt" -w /repo python:3.11-slim sh -c "pip install -q 'locust>=2.29,<3' && \
        locust -f tests/load/locustfile.py --host http://api:8000 --headless -u 20 -r 5 -t 90s"

Each user uploads Titanic once, then browses (lists, reads, menu, plan). The first three users
also start one `quick` job each: three parallel jobs is the design limit.
"""

import json
import os
import threading
import uuid
from pathlib import Path

from locust import HttpUser, between, task

TITANIC = Path(__file__).resolve().parents[2] / "sample_data" / "titanic.csv"
PASSWORD = "a-long-enough-password"
MAX_JOBS = 3
_TOKENS = (
    Path(os.environ["LOAD_TOKENS"]).read_text().split() if os.environ.get("LOAD_TOKENS") else []
)
_lock = threading.Lock()
_jobs_started = 0


class Analyst(HttpUser):
    wait_time = between(1, 3)

    def on_start(self) -> None:
        global _jobs_started
        with _lock:
            token = _TOKENS.pop() if _TOKENS else None
            self.may_start_job = _jobs_started < MAX_JOBS
            _jobs_started += self.may_start_job
        if token is None:
            email = f"load{uuid.uuid4().hex[:10]}@example.com"
            self.client.post("/api/v1/auth/register", json={"email": email, "password": PASSWORD})
            r = self.client.post("/api/v1/auth/login", json={"email": email, "password": PASSWORD})
            token = r.json()["access_token"]
        self.client.headers["Authorization"] = f"Bearer {token}"
        with TITANIC.open("rb") as f:
            up = self.client.post("/api/v1/datasets", files={"file": ("titanic.csv", f)})
        self.dataset_id = up.json()["id"]
        self.job_id: str | None = None

    @task(5)
    def browse(self) -> None:
        self.client.get("/api/v1/datasets", name="/datasets")
        self.client.get(f"/api/v1/datasets/{self.dataset_id}", name="/datasets/{id}")
        self.client.get("/api/v1/jobs", name="/jobs")

    @task(3)
    def menu(self) -> None:
        self.client.get("/api/v1/options/menu", name="/options/menu")
        self.client.get("/api/v1/algorithms", name="/algorithms")

    @task(2)
    def plan(self) -> None:
        body = {"dataset_id": self.dataset_id, "target": "Survived", "preset": "quick"}
        self.client.post("/api/v1/jobs/plan", data=json.dumps(body),
                         headers={"Content-Type": "application/json"}, name="/jobs/plan")  # fmt: skip

    @task(1)
    def start_job(self) -> None:
        if not self.may_start_job:
            self.client.get("/api/v1/jobs", name="/jobs")
        elif self.job_id is None:
            body = {"dataset_id": self.dataset_id, "target": "Survived", "preset": "quick",
                    "algorithms": ["logistic_regression"]}  # fmt: skip
            r = self.client.post("/api/v1/jobs", json=body, name="/jobs [create]")
            self.job_id = r.json().get("id") if r.ok else None
        else:
            self.client.get(f"/api/v1/jobs/{self.job_id}/status", name="/jobs/{id}/status")
