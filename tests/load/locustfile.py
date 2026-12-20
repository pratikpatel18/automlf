"""Light load test (TESTING.md §3): 20 concurrent users on the API, each with their own account.

    locust -f tests/load/locustfile.py --host http://localhost:8000 --headless -u 20 -r 5 -t 90s

Each user registers, uploads Titanic once, then browses (lists, reads, menu, plan) and
now and then starts a `quick` job. Keep the jobs few: three parallel jobs is the design limit.
"""

import json
import uuid
from pathlib import Path

from locust import HttpUser, between, task

TITANIC = Path(__file__).resolve().parents[2] / "sample_data" / "titanic.csv"
PASSWORD = "a-long-enough-password"


class Analyst(HttpUser):
    wait_time = between(1, 3)

    def on_start(self) -> None:
        email = f"load{uuid.uuid4().hex[:10]}@example.com"
        self.client.post("/api/v1/auth/register", json={"email": email, "password": PASSWORD})
        tok = self.client.post("/api/v1/auth/login", json={"email": email, "password": PASSWORD})
        self.client.headers["Authorization"] = f"Bearer {tok.json()['access_token']}"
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
        if self.job_id is None:
            body = {"dataset_id": self.dataset_id, "target": "Survived", "preset": "quick",
                    "algorithms": ["logistic_regression"]}  # fmt: skip
            r = self.client.post("/api/v1/jobs", json=body, name="/jobs [create]")
            self.job_id = r.json().get("id") if r.ok else None
        else:
            self.client.get(f"/api/v1/jobs/{self.job_id}/status", name="/jobs/{id}/status")
