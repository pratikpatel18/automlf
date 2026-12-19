"""Jobs, Job Progress and Results pages (TESTING.md §5.13) with a fake API."""

from datetime import UTC, datetime, timedelta

import pytest
from streamlit.testing.v1 import AppTest
from tests.unit.ui.conftest import LEADERBOARD, PLAN

from automl_forge.ui.api_client import ApiError
from automl_forge.ui.components import leaderboard, plan_view, stage_tracker
from automl_forge.ui.format import duration_text, expired

UI = "src/automl_forge/ui/pages"


def page(name, fake, **state):
    at = AppTest.from_file(f"{UI}/{name}", default_timeout=30)
    at.session_state["client"] = fake
    for k, v in state.items():
        at.session_state[k] = v
    return at.run()


def button(at, label):
    return next(b for b in at.button if b.label == label)


def has_button(at, label):
    return any(b.label == label for b in at.button)


# --- pure helpers ---------------------------------------------------------------------------------
def test_stage_tracker_progress_and_rows(fake):
    st = fake.job_status("job-run")
    assert stage_tracker.fraction(st) == pytest.approx(1 / 3)  # only `load` is done
    rows = stage_tracker.stage_rows(st)
    assert rows[1]["note"] == "50% 1/2 done" and rows[0]["time (s)"] == "0.4"
    assert stage_tracker.model_rows(st)[0]["score"] == 0.84  # best so far while running
    done = stage_tracker.model_rows(fake.job_status("job-done"))[0]
    assert done["score"] == 0.85  # the cv mean once finished


def test_leaderboard_frame_ranks_models_then_a_baseline_row():
    df = leaderboard.frame(LEADERBOARD)
    assert list(df["algorithm"]) == ["lightgbm", "logistic_regression", "baseline (no model)"]
    assert list(df["rank"]) == ["1", "2", ""]
    assert df["test"].tolist() == [0.86, 0.84, 0.5] and "f1" in df.columns
    assert "roc_auc" not in df.columns  # the ranking metric is the `test` column, not repeated


def test_resolved_plan_rows_show_value_who_and_why():
    rows = plan_view.resolved_rows(PLAN)
    assert rows[0]["imputation"] == "median (auto): skewed" and rows[0]["encoding"] == "-"
    steps = plan_view.pipeline_rows(PLAN["pipelines"]["lightgbm"])
    assert [r["step"] for r in steps] == ["scaling", "outliers: tenure"]  # one row per column


def test_duration_and_link_expiry():
    assert (
        duration_text(581) == "9 min 41 s"
        and duration_text(8.4) == "8 s"
        and duration_text(None) == "-"
    )
    soon = (datetime.now(UTC) + timedelta(minutes=5)).isoformat()
    gone = (datetime.now(UTC) - timedelta(minutes=1)).isoformat()
    assert not expired(soon) and expired(gone)


# --- Jobs -----------------------------------------------------------------------------------------
def test_jobs_page_lists_jobs_and_filters_by_status(fake):
    at = page("3_Jobs.py", fake)
    assert not at.exception, at.exception
    assert len(at.dataframe[0].value) == 3
    at.selectbox[0].select("failed").run()
    assert list(at.dataframe[0].value["name"]) == ["Broken one"]


def test_rerun_calls_the_api_and_selects_the_new_job(fake):
    at = page("3_Jobs.py", fake, job_id="job-done")
    button(at, "Rerun with the same choices").click().run()
    assert ("rerun", "job-done") in fake.calls and at.session_state["job_id"] == "job-new"


def test_delete_needs_the_checkbox_and_is_blocked_while_active(fake):
    at = page("3_Jobs.py", fake, job_id="job-done")
    assert not has_button(at, "Delete job")  # hidden until confirmed
    at.checkbox(key="del:job-done").check().run()
    button(at, "Delete job").click().run()
    assert ("delete", "job-done") in fake.calls
    running = page("3_Jobs.py", fake, job_id="job-run")
    assert any("Cancel the job before deleting" in i.value for i in running.info)
    assert has_button(running, "Cancel job") and not has_button(running, "Delete job")


def test_results_button_only_for_finished_jobs(fake):
    assert has_button(page("3_Jobs.py", fake, job_id="job-done"), "Open results")
    assert not has_button(page("3_Jobs.py", fake, job_id="job-run"), "Open results")


def test_jobs_page_with_no_jobs_says_so(fake):
    fake.jobs = []
    assert "No jobs here yet" in page("3_Jobs.py", fake).info[0].value


# --- Job Progress ---------------------------------------------------------------------------------
def test_a_running_job_shows_stages_models_and_cancel(fake):
    at = page("4_Job_Progress.py", fake, job_id="job-run")
    assert not at.exception, at.exception
    assert at.dataframe[0].value["stage"].tolist() == ["load", "train", "compare"]
    assert at.dataframe[1].value["algorithm"].tolist() == ["lightgbm"]
    button(at, "Cancel job").click().run()
    assert ("cancel", "job-run") in fake.calls


def test_finished_jobs_show_the_outcome_and_no_cancel(fake):
    ok = page("4_Job_Progress.py", fake, job_id="job-done")
    assert not has_button(ok, "Cancel job") and "Best score: 0.8600" in ok.success[0].value
    assert has_button(ok, "Open results")
    bad = page("4_Job_Progress.py", fake, job_id="job-bad")
    assert bad.error[0].value == "train: all models failed" and not has_button(bad, "Open results")
    fake.jobs.append({**fake.jobs[0], "id": "job-c", "status": "cancelled"})
    assert "cancelled" in page("4_Job_Progress.py", fake, job_id="job-c").warning[0].value


def test_a_partial_success_says_some_models_failed(fake):
    fake.jobs[0]["status"] = "partial_success"
    assert any("Some models failed" in w.value for w in page("4_Job_Progress.py", fake, job_id="job-done").warning)  # fmt: skip


# --- Results --------------------------------------------------------------------------------------
SECTIONS = ["Overview", "EDA", "Cleaning log", "Plan & pipelines", "Leaderboard",
            "Evaluation", "Explainability", "Downloads"]  # fmt: skip


def results(fake, section="Overview", **state):
    at = page("5_Results.py", fake, job_id="job-done", **state)
    if section != "Overview":
        at.radio(key="res_section").set_value(section).run()
    return at


def test_only_finished_jobs_can_be_opened_and_with_none_it_says_so(fake):
    assert [o for o in page("5_Results.py", fake).selectbox[0].options] == [
        "Churn model (2026-12-19 10:00)"
    ]
    fake.jobs = [fake.jobs[1]]
    assert "No finished jobs" in page("5_Results.py", fake).info[0].value


@pytest.mark.parametrize("section", SECTIONS)
def test_every_section_renders_without_errors(fake, section):
    at = results(fake, section)
    assert not at.exception, (section, at.exception)
    assert at.radio(key="res_section").options == SECTIONS


def test_overview_shows_the_headline_numbers_and_each_warning_once(fake):
    at = results(fake)
    m = {x.label: x.value for x in at.metric}
    assert (
        m["Best model"] == "lightgbm"
        and m["Test roc_auc"] == "0.8600"
        and m["Took"] == "9 min 41 s"
    )
    assert at.metric[1].delta == "+0.3600 vs baseline"
    assert [w.value for w in at.warning] == ["CV 0.85 and test 0.86 differ"]  # internal code hidden


def test_sections_fetch_only_what_they_need_and_remember_it(fake):
    at = results(fake, "Leaderboard")
    assert [c[1] for c in fake.calls if c[0] == "result"] == ["leaderboard"]  # nothing else loaded
    at.radio(key="res_section").set_value("Cleaning log").run()
    at.radio(key="res_section").set_value("Leaderboard").run()
    assert [c[1] for c in fake.calls if c[0] == "result"].count("leaderboard") == 1  # memoised


def test_evaluation_draws_the_models_plots_and_metrics(fake):
    at = results(fake, "Evaluation")
    assert len(at.get("plotly_chart")) == 2 and at.dataframe[0].value["f1"].iloc[0] == 0.6
    at.selectbox(key="res_model:job-done").select("logistic_regression").run()
    assert any(c[1] == "evaluation/logistic_regression" for c in fake.calls if c[0] == "result")


def test_explainability_defaults_to_the_best_and_explains_a_missing_one(fake):
    at = results(fake, "Explainability")
    assert len(at.get("plotly_chart")) == 1 and "shap_tree" in at.caption[0].value
    at.selectbox(key="res_model:job-done").select("logistic_regression").run()
    assert not at.exception and "No explanation for this model" in at.info[0].value


def test_downloads_make_no_link_until_asked_and_then_show_checksum_and_button(fake):
    at = results(fake, "Downloads")
    assert not any(
        c[1] == "download" for c in fake.calls if c[0] == "result"
    )  # not counted/audited
    button(at, "Get ZIP").click().run()
    assert sum(c[1] == "download" for c in fake.calls if c[0] == "result") == 1
    assert len(at.get("link_button")) == 1 and "b" * 64 in " ".join(c.value for c in at.caption)
    at.radio(key="res_section").set_value("Leaderboard").run()
    at.radio(key="res_section").set_value("Downloads").run()
    assert len(at.get("link_button")) == 1  # the link survives a rerun without another call
    assert sum(c[1] == "download" for c in fake.calls if c[0] == "result") == 1


def test_an_expired_link_is_replaced_by_a_hint_and_a_missing_pdf_by_a_message(fake):
    gone = (datetime.now(UTC) - timedelta(minutes=1)).isoformat()
    at = results(fake, "Downloads", links={"job-done:zip": {"url": "u", "expires_at": gone, "sha256": "c" * 64, "size_bytes": 1}})  # fmt: skip
    assert len(at.get("link_button")) == 0 and any("expired" in c.value for c in at.caption)
    button(at, "Get PDF report").click().run()
    assert any("No PDF report" in i.value for i in at.info) and not at.exception


# --- Admin ----------------------------------------------------------------------------------------
def test_admin_page_shows_users_jobs_and_platform_numbers(fake):
    at = page("7_Admin.py", fake)
    assert not at.exception, at.exception
    assert at.dataframe[0].value["email"].tolist() == ["me@example.com", "bob@example.com"]
    assert [m.value for m in at.metric] == ["2", "3", "4.2 MB", "2 min 0 s"]
    assert len(at.dataframe) == 2  # users + jobs


def test_admin_can_deactivate_and_promote_a_user(fake):
    at = page("7_Admin.py", fake)
    at.selectbox[0].select("bob@example.com").run()
    button(at, "Deactivate this user").click().run()
    button(at, "Make this user an admin").click().run()
    assert ("patch_user", "u1", {"is_active": False}) in fake.calls
    assert ("patch_user", "u1", {"role": "admin"}) in fake.calls


def test_a_normal_user_sees_nothing_of_the_admin_page(fake):
    fake.role = "user"
    at = page("7_Admin.py", fake)
    assert "for administrators" in at.info[0].value and not at.dataframe


# --- Deployments ----------------------------------------------------------------------------------
def test_deploy_shows_the_key_once_with_a_hint_to_copy_it(fake):
    at = results(fake, "Downloads")
    button(at, "Deploy best model").click().run()
    assert ("deploy", "job-done") in fake.calls and not at.exception
    assert at.code[0].value == "amf_secretkeyvalue" and "only once" in at.success[0].value


def test_deployments_page_lists_and_acts(fake):
    at = page("6_Deployments.py", fake)
    assert not at.exception, at.exception
    assert at.dataframe[0].value["requests"].tolist() == [7]
    assert "X-API-Key" in at.code[0].value and "dep-1" in at.code[0].value
    button(at, "Pause").click().run()
    button(at, "Make a new key").click().run()
    assert ("dep_action", "dep-1", "pause") in fake.calls
    assert at.code[-1].value == "amf_newkey" and "only once" in at.warning[0].value
    at.checkbox(key="del:dep-1").check().run()
    button(at, "Delete deployment").click().run()
    assert ("dep_delete", "dep-1") in fake.calls


def test_drift_report_shows_the_verdict_and_link(fake):
    at = page("6_Deployments.py", fake)
    button(at, "Make a drift report").click().run()
    assert ("drift", "dep-1", 7) in fake.calls
    assert [m.value for m in at.metric] == ["Yes", "40%", "60"]
    assert "income" in at.markdown[-1].value and len(at.get("link_button")) == 1


def test_not_enough_predictions_for_drift_is_a_plain_message(fake):
    fake.drift_error = ApiError(
        409, "Only 3 predictions in the last 7 days; at least 10 are needed"
    )
    at = page("6_Deployments.py", fake)
    button(at, "Make a drift report").click().run()
    assert not at.exception and "at least 10" in at.error[0].value


def test_paused_deployments_offer_resume_and_none_says_so(fake):
    fake.deps[0]["status"] = "paused"
    assert has_button(page("6_Deployments.py", fake), "Resume")
    fake.deps = []
    assert "Nothing deployed yet" in page("6_Deployments.py", fake).info[0].value
