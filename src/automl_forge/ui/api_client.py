"""Thin wrapper over the REST API for the dashboard: bearer token, one refresh, clean errors."""

from __future__ import annotations

import os
from typing import Any

import httpx

DEFAULT_URL = "http://localhost:8000/api/v1"


class ApiError(Exception):
    """Any failed call. `errors` carries the API's rule list (`[{rule|field, message}]`)."""

    def __init__(self, status: int, detail: str, errors: list[dict[str, Any]] | None = None):
        super().__init__(detail)
        self.status, self.detail, self.errors = status, detail, errors or []


class ApiClient:
    def __init__(
        self,
        base_url: str | None = None,
        tokens: dict[str, str] | None = None,
        http: httpx.Client | None = None,
        visitor: str = "",
    ):
        self.tokens: dict[str, str] = tokens if tokens is not None else {}
        self.http = http or httpx.Client(
            base_url=base_url or os.environ.get("API_BASE_URL", DEFAULT_URL), timeout=120
        )
        if visitor:  # or the API's sign-in limit would count everyone together, as this server
            self.http.headers["X-Forwarded-For"] = visitor

    @property
    def logged_in(self) -> bool:
        return bool(self.tokens.get("access_token"))

    # -- plumbing -----------------------------------------------------------------------------
    def _send(self, method: str, path: str, auth: bool, **kw: Any) -> httpx.Response:
        headers = {"Authorization": f"Bearer {self.tokens['access_token']}"} if auth else {}
        try:
            return self.http.request(method, path, headers=headers, **kw)
        except httpx.HTTPError as exc:
            raise ApiError(0, "Cannot reach the server. Is it running?") from exc

    def _refresh(self) -> bool:
        try:
            r = self.http.post(
                "/auth/refresh", json={"refresh_token": self.tokens["refresh_token"]}
            )
        except httpx.HTTPError:
            return False
        if r.status_code != 200:
            self.tokens.clear()  # the session is over: the page asks for a new login
            return False
        self.tokens.update(r.json())
        return True

    def _call(self, method: str, path: str, auth: bool = True, **kw: Any) -> Any:
        r = self._send(method, path, auth, **kw)
        if r.status_code == 401 and auth and self.tokens.get("refresh_token") and self._refresh():
            r = self._send(method, path, auth, **kw)
        if r.is_success:
            return r.json() if r.content else None
        try:
            body = r.json()
        except ValueError:
            body = {}
        raise ApiError(r.status_code, body.get("detail") or r.reason_phrase, body.get("errors"))

    # -- auth ---------------------------------------------------------------------------------
    def register(self, email: str, password: str, full_name: str | None = None) -> None:
        body = {"email": email, "password": password, "full_name": full_name or None}
        self._call("POST", "/auth/register", auth=False, json=body)

    def login(self, email: str, password: str) -> None:
        pair = self._call(
            "POST", "/auth/login", auth=False, json={"email": email, "password": password}
        )
        self.tokens.update(pair)

    def me(self) -> dict[str, Any]:
        return self._call("GET", "/auth/me")  # type: ignore[no-any-return]

    def logout(self) -> None:
        try:
            if self.tokens.get("refresh_token"):
                self._call(
                    "POST", "/auth/logout", json={"refresh_token": self.tokens["refresh_token"]}
                )
        except ApiError:
            pass  # the token may already be gone; the local session ends either way
        self.tokens.clear()

    # -- datasets -----------------------------------------------------------------------------
    def list_datasets(self, limit: int = 100) -> list[dict[str, Any]]:
        return self._call("GET", "/datasets", params={"limit": limit})["items"]  # type: ignore[no-any-return]

    def get_dataset(self, dataset_id: str) -> dict[str, Any]:
        return self._call("GET", f"/datasets/{dataset_id}")  # type: ignore[no-any-return]

    def upload(self, filename: str, data: bytes, name: str | None = None) -> dict[str, Any]:
        form = {"name": name} if name else None
        return self._call("POST", "/datasets", files={"file": (filename, data)}, data=form)  # type: ignore[no-any-return]

    def preview(self, dataset_id: str, rows: int = 100) -> dict[str, Any]:
        return self._call("GET", f"/datasets/{dataset_id}/preview", params={"rows": rows})  # type: ignore[no-any-return]

    def target_suggestion(self, dataset_id: str, target: str) -> dict[str, Any]:
        return self._call(  # type: ignore[no-any-return]
            "GET", f"/datasets/{dataset_id}/target-suggestion", params={"target": target}
        )

    def delete_dataset(self, dataset_id: str) -> None:
        self._call("DELETE", f"/datasets/{dataset_id}")

    # -- menu card, presets, jobs -------------------------------------------------------------
    def menu(self, dataset_id: str | None = None, target: str | None = None) -> dict[str, Any]:
        params = {k: v for k, v in {"dataset_id": dataset_id, "target": target}.items() if v}
        return self._call("GET", "/options/menu", params=params)  # type: ignore[no-any-return]

    def plan(self, config: dict[str, Any]) -> dict[str, Any]:
        return self._call("POST", "/jobs/plan", json=config)  # type: ignore[no-any-return]

    def create_job(self, config: dict[str, Any]) -> dict[str, Any]:
        return self._call("POST", "/jobs", json=config)  # type: ignore[no-any-return]

    def job_status(self, job_id: str) -> dict[str, Any]:
        return self._call("GET", f"/jobs/{job_id}/status")  # type: ignore[no-any-return]

    def list_jobs(self, status: str | None = None, limit: int = 50) -> list[dict[str, Any]]:
        params: dict[str, Any] = {"limit": limit, **({"status": status} if status else {})}
        return self._call("GET", "/jobs", params=params)["items"]  # type: ignore[no-any-return]

    def deploy_job(self, job_id: str) -> dict[str, Any]:
        return self._call("POST", f"/jobs/{job_id}/deploy")  # type: ignore[no-any-return]

    def deployments(self) -> list[dict[str, Any]]:
        return self._call("GET", "/deployments", params={"limit": 100})["items"]  # type: ignore[no-any-return]

    def deployment_action(self, deployment_id: str, action: str) -> dict[str, Any]:
        """action: pause, resume or rotate-key (the last one returns the new key once)."""
        return self._call("POST", f"/deployments/{deployment_id}/{action}")  # type: ignore[no-any-return]

    def delete_deployment(self, deployment_id: str) -> None:
        self._call("DELETE", f"/deployments/{deployment_id}")

    def drift(self, deployment_id: str, window_days: int = 7) -> dict[str, Any]:
        return self._call(  # type: ignore[no-any-return]
            "GET", f"/deployments/{deployment_id}/drift", params={"window_days": window_days}
        )

    def admin_users(self, limit: int = 100) -> list[dict[str, Any]]:
        return self._call("GET", "/admin/users", params={"limit": limit})["items"]  # type: ignore[no-any-return]

    def admin_patch_user(self, user_id: str, **changes: Any) -> dict[str, Any]:
        return self._call("PATCH", f"/admin/users/{user_id}", json=changes)  # type: ignore[no-any-return]

    def admin_jobs(self, status: str | None = None) -> list[dict[str, Any]]:
        params: dict[str, Any] = {"limit": 100, **({"status": status} if status else {})}
        return self._call("GET", "/admin/jobs", params=params)["items"]  # type: ignore[no-any-return]

    def admin_stats(self) -> dict[str, Any]:
        return self._call("GET", "/admin/stats")  # type: ignore[no-any-return]

    def get_job(self, job_id: str) -> dict[str, Any]:
        return self._call("GET", f"/jobs/{job_id}")  # type: ignore[no-any-return]

    def cancel_job(self, job_id: str) -> None:
        self._call("POST", f"/jobs/{job_id}/cancel")

    def rerun_job(self, job_id: str) -> dict[str, Any]:
        return self._call("POST", f"/jobs/{job_id}/rerun")  # type: ignore[no-any-return]

    def delete_job(self, job_id: str) -> None:
        self._call("DELETE", f"/jobs/{job_id}")

    def result(self, job_id: str, what: str, **params: Any) -> Any:
        """GET /jobs/{id}/<what>: profile, eda, cleaning-log, plan, leaderboard, evaluation/<key>,
        explainability, report, artifacts, download."""
        clean = {k: v for k, v in params.items() if v is not None}
        return self._call("GET", f"/jobs/{job_id}/{what}", params=clean)

    def names(self) -> dict[str, str]:
        """Display names of every algorithm and metric, by key."""
        return {
            x["key"]: x["display_name"]
            for p in ("/algorithms", "/metrics")
            for x in self._call("GET", p)
        }

    def get_preset(self, preset_id: str) -> dict[str, Any]:
        return self._call("GET", f"/presets/{preset_id}")  # type: ignore[no-any-return]

    def save_preset(self, name: str, config: dict[str, Any]) -> dict[str, Any]:
        return self._call("POST", "/presets", json={"name": name, "config": config})  # type: ignore[no-any-return]
