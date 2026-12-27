"""A fake API client with realistic data: the menu comes from the real schema builder."""

import pandas as pd
import pytest

from automl_forge.core.agents.profiler import light_profile
from automl_forge.core.menu import build_menu
from automl_forge.ui.api_client import ApiError

DS = "11111111-1111-1111-1111-111111111111"
PLOT = {"data": [{"type": "bar", "x": [1, 2], "y": [3, 4]}], "layout": {}}
LEADERBOARD = {
    "metric": "roc_auc", "greater_is_better": True, "best": "lightgbm", "failed": [], "warnings": [],
    "baseline": {"algorithm_key": "dummy", "test_score": 0.5, "test_metrics": {"roc_auc": 0.5, "f1": 0.0}},
    "items": [
        {"rank": 1, "algorithm_key": "lightgbm", "cv_mean": 0.85, "cv_std": 0.01, "test_score": 0.86,
         "test_metrics": {"roc_auc": 0.86, "f1": 0.6}, "fit_seconds": 4.2, "inference_ms_per_1k": 3.1,
         "model_size_bytes": 20480, "trials_done": 30},
        {"rank": 2, "algorithm_key": "logistic_regression", "cv_mean": 0.84, "cv_std": 0.02, "test_score": 0.84,
         "test_metrics": {"roc_auc": 0.84, "f1": 0.58}, "fit_seconds": 0.1, "inference_ms_per_1k": 1.0,
         "model_size_bytes": 8192, "trials_done": 1},
    ],
}  # fmt: skip
EDA = {
    "overview": {"n_rows": 80, "n_cols": 3, "duplicate_rows": 0, "missing_pct": 0.0},
    "task": {"task_type": "binary"},
    "target": {"plots": {"class_counts": PLOT}},
    "bivariate": {"stats": [{"column": "tenure", "kind": "numeric", "test": "Kruskal-Wallis", "p_value": 0.01,
                             "effect_name": "eta2", "effect": 0.2}], "plots": {"tenure": {"box": PLOT}}},
    "association": {"ranking": [{"column": "tenure", "mutual_info": 0.1}], "plots": {"ranking": PLOT}},
    "univariate": {"tenure": {"hist": PLOT}, "plan": {"bar": PLOT}},
    "missing": {"columns": [], "plots": {}, "co_missing": []},
    "correlations": {"plots": {"heatmap": PLOT}, "high_pairs": []},
    "warnings": [{"code": "id_like", "column": "customerID", "message": "customerID looks like an identifier."}],
    "insights": [{"rule": "strong_association", "columns": ["tenure"], "message": "`tenure` is linked to churn", "hint": None}],
}  # fmt: skip
CLEANING_LOG = [{"seq": 1, "stage": "clean", "action": "drop_column", "column": "customerID",
                 "decided_by": "auto", "reason": "ID-like", "params": {}, "rows_affected": None}]  # fmt: skip
PLAN = {
    "task_type": "binary", "warnings": [],
    "columns": {"tenure": {"name": "tenure", "type": "numeric", "missing_pct": 0.0,
                           "imputation": {"value": "median", "by": "auto", "reason": "skewed"},
                           "indicator": None, "skew": None, "encoding": None}},
    "pipelines": {"lightgbm": {"algorithm": "lightgbm",
                               "scaling": {"value": "none", "by": "auto", "reason": "trees"},
                               "outliers": {"tenure": {"value": "none", "by": "auto", "reason": "0% outliers"}},
                               "imbalance": {"value": "none", "by": "auto", "reason": "ratio 1.0"},
                               "feature_selection": {"value": "none", "by": "auto", "reason": "schema default"},
                               "pca": {"value": "off", "by": "auto", "reason": "disabled"},
                               "target_transform": {"value": "none", "by": "auto", "reason": "schema default"}}},
}  # fmt: skip
ARTIFACTS = [{"kind": "model", "name": "pipeline.joblib", "size_bytes": 8192, "sha256": "a" * 64}]


def html(at):
    """The page's own HTML (tables, job rows, sheets) as one string."""
    return "".join(e.proto.body for e in at.get("html"))


def job(job_id, name, status, error=None):
    return {"id": job_id, "dataset_id": DS, "name": name, "preset": "quick", "target": "churn",
            "task_type": "binary", "metric": "roc_auc", "status": status, "best_score": 0.86 if status == "succeeded" else None,
            "warnings": [{"code": "overfit_gap", "message": "CV 0.85 and test 0.86 differ"}] if status == "succeeded" else [],
            "error": error, "queued_at": "2026-12-19T10:00:00+00:00", "duration_seconds": 581.0 if status != "running" else None,
            "config": {"target": "churn", "preset": "quick"}}  # fmt: skip


def link(zip=False):
    from datetime import UTC, datetime, timedelta

    out = {
        "url": "http://minio/x?sig=1",
        "expires_at": (datetime.now(UTC) + timedelta(minutes=10)).isoformat(),
    }
    return {**out, "sha256": "b" * 64, "size_bytes": 1_200_000} if zip else out


def missing():
    raise ApiError(404, "This job has no PDF report")


def evaluation(algo):
    return {"algorithm_key": algo, "cv_mean": 0.85, "cv_std": 0.01, "test_score": 0.86,
            "test_metrics": {"roc_auc": 0.86, "f1": 0.6}, "plots": {"roc": PLOT, "pr": PLOT}}  # fmt: skip


def explanation(algo):
    if algo not in (None, "lightgbm"):
        raise ApiError(404, "No explanation")
    return {"algorithm": "lightgbm", "method": "shap_tree", "feature_space": "transformed", "warnings": [],
            "top_features": [{"rank": 1, "feature": "tenure", "mean_abs_shap": 1.2}], "plots": {"global_bar": PLOT}}  # fmt: skip


class FakeClient:
    def __init__(self):
        df = pd.DataFrame(
            {
                "tenure": [i % 24 for i in range(80)],
                "plan": ["a", "b"] * 40,
                "churn": ["No", "Yes"] * 40,
            }
        )
        self.schema, self.profile = light_profile(df)
        self.df, self.calls = df, []
        self.tokens = {"access_token": "t", "refresh_token": "r"}
        self.logged_in = True
        self.plan_error: ApiError | None = None
        self.saved = [{"id": "p1", "name": "My setup"}]
        self.drift_error = None
        self.deps = [
            {"id": "dep-1", "job_id": "job-done", "status": "active", "api_key_prefix": "amf_AbCd1234",
             "request_count": 7, "model_uri": "models:/job-x-best@champion",
             "endpoint": "http://s/v1/predict/dep-1", "created_at": "2026-12-19T10:00:00+00:00"},
        ]  # fmt: skip
        self.users = [
            {"id": "u0", "email": "me@example.com", "role": "admin", "is_active": True,
             "locked_until": None, "created_at": "2026-12-01T10:00:00+00:00"},
            {"id": "u1", "email": "bob@example.com", "role": "user", "is_active": True,
             "locked_until": None, "created_at": "2026-12-02T10:00:00+00:00"},
        ]  # fmt: skip
        self.jobs = [
            job("job-done", "Churn model", "succeeded"),
            job("job-run", "Running one", "running"),
            job("job-bad", "Broken one", "failed", error="train: all models failed"),
        ]
        self.results = {
            "leaderboard": lambda w, p: LEADERBOARD,
            "eda": lambda w, p: EDA,
            "cleaning-log": lambda w, p: CLEANING_LOG,
            "plan": lambda w, p: PLAN,
            "artifacts": lambda w, p: ARTIFACTS,
            "download": lambda w, p: link(zip=True),
            "evaluation": lambda w, p: evaluation(w.split("/")[1]),
            "explainability": lambda w, p: explanation(p.get("algorithm_key")),
            "report": lambda w, p: link() if p["format"] == "html" else missing(),
        }

    def _log(self, name, *args):
        self.calls.append((name, *args))

    def list_datasets(self, limit=100):
        return [{"id": DS, "name": "Telco", "status": "ready", "n_rows": 80, "n_cols": 3}]

    def get_dataset(self, ds):
        return {**self.list_datasets()[0], "schema": self.schema, "profile_summary": self.profile}

    def delete_dataset(self, ds):
        self._log("delete_dataset", ds)

    def preview(self, ds, rows=100):
        return {"columns": list(self.df.columns), "rows": self.df.head(5).values.tolist()}

    def target_suggestion(self, ds, target):
        self._log("target", target)
        return {"task_type": "binary", "class_balance": {"No": 0.5, "Yes": 0.5}, "warnings": []}

    def menu(self, ds=None, target=None):
        self._log("menu", target)
        return build_menu(self.profile, 80, "binary", self.saved)

    def plan(self, config):
        self._log("plan", config)
        if self.plan_error:
            raise self.plan_error
        return {"task_type": "binary", "warnings": [], "pipelines": {"ridge": ["impute", "Ridge"]},
                "columns": [{"name": "tenure", "final_type": "numeric", "steps": [
                    {"action": "scale", "decided_by": "auto", "reason": "needs scaling"}]}]}  # fmt: skip

    def create_job(self, config):
        self._log("create", config)
        self.jobs.append(job("job-1", "New job", "queued"))
        return {"id": "job-1", "status": "queued"}

    def get_preset(self, pid):
        return {"id": pid, "config": {"preset": "quick", "tuning": {"mode": "optuna"}}}

    def save_preset(self, name, config):
        self._log("save_preset", name, config)
        return {"id": "p2"}

    # -- deployments ------------------------------------------------------------------------
    def deploy_job(self, job_id):
        self._log("deploy", job_id)
        return {"deployment_id": "dep-1", "api_key": "amf_secretkeyvalue", "endpoint": "http://s/v1/predict/dep-1"}  # fmt: skip

    def deployments(self):
        return self.deps

    def deployment_action(self, dep_id, action):
        self._log("dep_action", dep_id, action)
        return {"api_key": "amf_newkey"} if action == "rotate-key" else {}

    def delete_deployment(self, dep_id):
        self._log("dep_delete", dep_id)

    def drift(self, dep_id, window_days=7):
        self._log("drift", dep_id, window_days)
        if self.drift_error:
            raise self.drift_error
        return {"window_days": window_days, "n_reference": 500, "n_current": 60, "dataset_drift": True,
                "share_drifted": 0.4, "drifted_columns": ["income"], "columns": {},
                "report_url": "http://minio/report.html"}  # fmt: skip

    # -- admin ------------------------------------------------------------------------------
    role = "admin"

    def me(self):
        return {"id": "u0", "email": "me@example.com", "role": self.role}

    def admin_users(self, limit=100):
        return self.users

    def admin_patch_user(self, user_id, **changes):
        self._log("patch_user", user_id, changes)
        return {}

    def admin_jobs(self, status=None):
        return [j for j in self.jobs if status in (None, j["status"])]

    def admin_stats(self):
        return {"users": 2, "active_users": 1, "datasets": 3, "storage_bytes": 4_200_000,
                "avg_job_seconds": 120.0, "jobs_by_status": {"succeeded": 2, "failed": 1}}  # fmt: skip

    def names(self):
        return {"lightgbm": "LightGBM", "logistic_regression": "Logistic Regression",
                "roc_auc": "ROC AUC", "f1": "F1"}  # fmt: skip

    # -- jobs and results -------------------------------------------------------------------
    def list_jobs(self, status=None, limit=50):
        return [j for j in self.jobs if status in (None, j["status"])]

    def job_status(self, job_id):
        self._log("status", job_id)
        j = next(j for j in self.jobs if j["id"] == job_id)
        run = j["status"] == "running"
        return {
            "id": job_id,
            "status": j["status"],
            "elapsed_seconds": 42.0,
            "stages": [
                {"stage": "load", "status": "succeeded", "duration_seconds": 0.4},
                {
                    "stage": "train",
                    "status": "running" if run else "succeeded",
                    "progress": 0.5,
                    "message": "1/2 done",
                },  # fmt: skip
                {"stage": "compare", "status": "pending" if run else "succeeded"},
            ],
            "models": [
                {
                    "algorithm_key": "lightgbm",
                    "status": "running" if run else "succeeded",
                    "trials_done": 12,
                    "cv_mean": None if run else 0.85,
                    "best_cv_so_far": 0.84,
                }
            ],  # fmt: skip
        }

    def get_job(self, job_id):
        return next(j for j in self.jobs if j["id"] == job_id)

    def cancel_job(self, job_id):
        self._log("cancel", job_id)

    def rerun_job(self, job_id):
        self._log("rerun", job_id)
        return {"id": "job-new", "status": "queued"}

    def delete_job(self, job_id):
        self._log("delete", job_id)

    def result(self, job_id, what, **params):
        self._log("result", what, params)
        return self.results[what.split("/")[0]](what, params)

    def logout(self):
        self.tokens.clear()


@pytest.fixture
def fake():
    return FakeClient()
