"""Jobs, Progress and Results pages on a real run (TESTING.md §5.14 E2E 1, 3, 4).

The pages run under Streamlit's AppTest with a real ApiClient wired to the app in-process; the
flow is the real one (a thread stands in for the Prefect worker, like in test_jobs_api)."""

import io
import time
import uuid

import httpx
import pytest
from fastapi.testclient import TestClient
from streamlit.testing.v1 import AppTest
from tests.integration.test_jobs_api import (  # noqa: F401  (fixtures)
    CONFIG,
    _remove_stored_objects,
    real_flow,
)
from tests.unit.core.test_packager import raw_frame

from automl_forge.api.main import app
from automl_forge.ui.api_client import ApiClient, ApiError

pytestmark = pytest.mark.integration
UI = "src/automl_forge/ui/pages"
SECTIONS = ["Overview", "EDA", "Cleaning log", "Plan & pipelines", "Leaderboard",
            "Evaluation", "Explainability", "Downloads"]  # fmt: skip


def new_user(client) -> ApiClient:  # noqa: ARG001  (`client` sets up the DB and storage)
    api = ApiClient(http=TestClient(app, base_url="http://testserver/api/v1"))
    email = f"{uuid.uuid4().hex[:8]}@example.com"
    api.register(email, "a-long-enough-pass")
    api.login(email, "a-long-enough-pass")
    return api


def upload(api) -> str:
    buf = io.StringIO()
    raw_frame(n=240).to_csv(buf, index=False)
    return api.upload("d.csv", buf.getvalue().encode(), "Demo")["id"]


def page(name, api, **state):
    at = AppTest.from_file(f"{UI}/{name}", default_timeout=60)
    at.session_state["client"] = api
    for k, v in state.items():
        at.session_state[k] = v
    return at.run()


def wait_for(api, job_id, done, seconds=240):
    end = time.time() + seconds
    while time.time() < end:
        st = api.job_status(job_id)
        if done(st):
            return st
        time.sleep(1)
    raise AssertionError(f"timed out: {api.job_status(job_id)['status']}")


def test_jobs_progress_and_all_eight_results_sections_on_a_real_run(client, real_flow):  # noqa: F811
    api = new_user(client)
    ds = upload(api)
    jid = api.create_job({"dataset_id": ds, **CONFIG})["id"]
    wait_for(api, jid, lambda s: s["status"] not in ("queued", "running"))

    jobs = page("3_Jobs.py", api, job_id=jid)
    assert not jobs.exception and jobs.dataframe[0].value["status"].tolist() == ["succeeded"]
    prog = page("4_Job_Progress.py", api, job_id=jid)
    assert not prog.exception and "Best score" in prog.success[0].value
    assert set(prog.dataframe[0].value["status"]) == {"succeeded"}  # all ten stages

    at = page("5_Results.py", api, job_id=jid)
    for section in SECTIONS:
        at.radio(key="res_section").set_value(section).run()
        assert not at.exception, (section, at.exception)
    at.radio(key="res_section").set_value("Overview").run()
    assert at.metric[0].value in ("logistic_regression", "decision_tree")
    assert at.metric[1].delta.endswith("vs baseline")
    at.radio(key="res_section").set_value("Evaluation").run()
    assert len(at.get("plotly_chart")) >= 3  # roc, pr, confusion matrix, calibration
    at.radio(key="res_section").set_value("Explainability").run()
    assert len(at.get("plotly_chart")) >= 1 and "shap" in at.caption[0].value
    at.radio(key="res_section").set_value("EDA").run()
    assert len(at.get("plotly_chart")) >= 1
    at.radio(key="res_section").set_value("Downloads").run()
    next(b for b in at.button if b.label == "Get ZIP").click().run()
    link = at.session_state["links"][f"{jid}:zip"]
    zipped = httpx.get(link["url"])
    assert (
        zipped.status_code == 200 and len(zipped.content) == link["size_bytes"]
    )  # real MinIO link
    assert len(at.get("link_button")) == 1


def test_cancel_a_running_job_from_the_progress_page(client, real_flow):  # noqa: F811
    api = new_user(client)
    ds = upload(api)
    tuned = {**CONFIG, "algorithms": ["random_forest", "gradient_boosting", "xgboost", "lightgbm"],
             "tuning": {"mode": "optuna", "max_trials_per_algorithm": 200, "budget_minutes": 10}}  # fmt: skip
    jid = api.create_job({"dataset_id": ds, **tuned})["id"]
    wait_for(api, jid, lambda s: any(x["stage"] == "train" and x["status"] == "running" for x in s["stages"]))  # fmt: skip
    at = page("4_Job_Progress.py", api, job_id=jid)
    next(b for b in at.button if b.label == "Cancel job").click().run()
    assert not at.exception
    st = wait_for(api, jid, lambda s: s["status"] not in ("queued", "running"), seconds=90)
    assert st["status"] == "cancelled"
    done = page("4_Job_Progress.py", api, job_id=jid)
    assert "cancelled" in done.warning[0].value and not any(b.label == "Cancel job" for b in done.button)  # fmt: skip


def test_a_second_user_sees_none_of_the_first_users_jobs(client, real_flow):  # noqa: F811
    a, b = new_user(client), new_user(client)
    jid = a.create_job({"dataset_id": upload(a), **CONFIG})["id"]
    assert page("3_Jobs.py", b).info[0].value.startswith("No jobs here yet")
    with pytest.raises(ApiError) as e:
        b.result(jid, "leaderboard")
    assert e.value.status == 404
    wait_for(a, jid, lambda s: s["status"] not in ("queued", "running"))  # let the flow finish
    assert "No finished jobs" in page("5_Results.py", b, job_id=jid).info[0].value


def test_house_prices_log1p_and_a_column_override_show_in_the_cleaning_log(client, real_flow):  # noqa: F811
    """E2E 2: a regression with a log1p target and a user override on LotFrontage."""
    api = new_user(client)
    with open("sample_data/house_prices.csv", "rb") as f:
        ds = api.upload("house_prices.csv", f.read(), "House Prices")["id"]
    cfg = {
        "dataset_id": ds, "target": "SalePrice", "preset": "quick",
        "algorithms": ["ridge", "decision_tree"], "tuning": {"mode": "defaults_only"},
        "evaluation": {"cv_folds": 3, "metric": "rmse"},
        "explainability": {"enabled": False}, "output": {"report_formats": ["html"]},
        "preprocessing": {"target_transform": "log1p"},
        "column_overrides": {"LotFrontage": {"imputation": "median"}},
    }  # fmt: skip
    jid = api.create_job(cfg)["id"]
    st = wait_for(api, jid, lambda s: s["status"] not in ("queued", "running"), seconds=280)
    assert st["status"] in ("succeeded", "partial_success"), st
    at = page("5_Results.py", api, job_id=jid)
    at.radio(key="res_section").set_value("Cleaning log").run()
    assert not at.exception, at.exception
    log = at.dataframe[0].value
    mine = log[(log["column"] == "LotFrontage") & (log["decided_by"] == "user")]
    assert len(mine) >= 1, log[["column", "action", "decided_by"]].head(20)
    at.radio(key="res_section").set_value("Plan & pipelines").run()
    assert not at.exception and "regression" in at.markdown[0].value
    at.radio(key="res_section").set_value("Overview").run()
    assert at.metric[0].value in ("ridge", "decision_tree") and not at.exception
