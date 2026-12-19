"""A fake API client with realistic data: the menu comes from the real schema builder."""

import pandas as pd
import pytest

from automl_forge.core.agents.profiler import light_profile
from automl_forge.core.menu import build_menu
from automl_forge.ui.api_client import ApiError

DS = "11111111-1111-1111-1111-111111111111"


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

    def _log(self, name, *args):
        self.calls.append((name, *args))

    def list_datasets(self, limit=100):
        return [{"id": DS, "name": "Telco", "status": "ready", "n_rows": 80, "n_cols": 3}]

    def get_dataset(self, ds):
        return {**self.list_datasets()[0], "schema": self.schema, "profile_summary": self.profile}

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
        return {"id": "job-1", "status": "queued"}

    def job_status(self, job_id):
        return {"status": "queued", "stages": [{"stage": "load", "status": "pending"}]}

    def get_preset(self, pid):
        return {"id": pid, "config": {"preset": "quick", "tuning": {"mode": "optuna"}}}

    def save_preset(self, name, config):
        self._log("save_preset", name, config)
        return {"id": "p2"}

    def logout(self):
        self.tokens.clear()


@pytest.fixture
def fake():
    return FakeClient()
