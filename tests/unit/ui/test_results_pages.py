"""Jobs, Job Progress and Results pages (TESTING.md §5.13) with a fake API."""

from datetime import UTC, datetime, timedelta

import pytest
from streamlit.testing.v1 import AppTest
from tests.unit.ui.conftest import LEADERBOARD, PLAN, html

from automl_forge.ui.api_client import ApiError
from automl_forge.ui.components import leaderboard, plan_view, stage_tracker
from automl_forge.ui.format import ago, duration_text, expired, score_text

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


def keys(at):
    return {b.key for b in at.button}


# --- pure helpers ---------------------------------------------------------------------------------
def test_stage_tracker_progress_and_rows(fake):
    st = fake.job_status("job-run")
    assert stage_tracker.fraction(st) == pytest.approx(1 / 3)  # only `load` is done
    assert stage_tracker.step_text(st) == "Step 2 of 3: train and tune the models"
    rows = stage_tracker.stage_rows(st)
    assert "0 of 1 models done" in rows[1][0] and rows[0][2] == "0.4 s"
    assert stage_tracker.model_rows(st)[0][-1] == "0.8400"  # best so far while running
    done = stage_tracker.model_rows(fake.job_status("job-done"))[0]
    assert done[-1] == "0.8500"  # the cv mean once finished


def test_leaderboard_frame_ranks_models_then_a_baseline_row():
    df = leaderboard.frame(LEADERBOARD, {"lightgbm": "LightGBM", "roc_auc": "ROC AUC", "f1": "F1"})
    assert list(df["Model"]) == ["LightGBM", "logistic_regression", "Baseline (no model)"]
    assert list(df["Rank"]) == ["1", "2", ""]  # a key without a display name stays as it is
    assert df["Test ROC AUC"].tolist() == [0.86, 0.84, 0.5] and "F1" in df.columns
    assert "ROC AUC" not in df.columns  # the ranking metric is the Test column, not repeated


def test_the_finished_plan_lists_only_steps_that_did_something():
    tenure = PLAN["columns"]["tenure"]
    assert plan_view.column_steps(tenure) == []  # no blanks, so nothing was filled
    [step] = plan_view.column_steps({**tenure, "missing_pct": 2.0})
    assert plan_view.describe(step) == "Fill blanks with the median" and step["reason"] == "skewed"
    model = PLAN["pipelines"]["lightgbm"]
    assert [plan_view.describe(s) for s in plan_view.model_steps(model)] == [
        "No scaling",
        "No rebalancing",
    ]
    capped = {c: {"value": "iqr_cap", "by": "auto", "reason": "outliers"} for c in ("a", "b")}
    steps = plan_view.model_steps({**model, "outliers": capped})
    assert steps[1]["reason"] == "In a, b"  # one line for both columns


def test_a_step_logged_once_per_model_is_one_line_and_the_persons_columns_come_first():
    cap = {"action": "cap_outliers", "detail": "iqr_cap", "decided_by": "auto", "reason": "7%"}
    assert len(plan_view.merged([cap, dict(cap)])) == 1
    mine = {"action": "drop_column", "decided_by": "user", "reason": "Column override: exclude"}
    page = plan_view.columns_sheet(
        [("a", "numeric", [cap]), ("b", "dropped", [mine])], "The plan", "", "What will happen"
    )
    assert page.index(">b<") < page.index(">a<") and "Leave it out" in page
    assert "You decided 1 of 2 columns." in page


def test_the_log_marks_where_the_test_rows_leave_and_names_the_model():
    log = [
        {"stage": "split", "action": "split", "column": None, "decided_by": "system",
         "reason": "80 / 20", "params": {}},
        {"stage": "preprocess", "action": "cap_outliers", "column": "fare", "decided_by": "auto",
         "reason": "svm needs it", "params": {"algorithm": "svm", "strategy": "iqr_cap"}},
    ]  # fmt: skip
    rows = plan_view.log_rows(log, lambda key: {"svm": "Support Vector Machine"}[key])
    assert rows.count('class="cut"') == 1 and rows.index("80 / 20") < rows.index('class="cut"')
    assert "Cap outliers by IQR for Support Vector Machine" in rows and "svm" not in rows


def test_duration_score_age_and_link_expiry():
    assert duration_text(581) == "9 min 41 s" and duration_text(None) == "-"
    assert duration_text(8.4) == "8.4 s" and duration_text(42) == "42 s"
    assert score_text(0.85194) == "0.8519" and score_text(-28999.5) == "-29,000"
    assert score_text(0.0) == "0.0000" and score_text(None) == "-"
    now = datetime.now(UTC)
    assert ago(now.isoformat()) == "just now"
    assert ago((now - timedelta(minutes=5, seconds=9)).isoformat()) == "5 min ago"
    assert ago((now - timedelta(hours=26)).isoformat()) == "26 h ago"
    assert ago((now - timedelta(days=5, hours=1)).isoformat()) == "5 days ago"
    assert ago("2026-01-02T10:00:00+00:00") == "02 Jan 2026"
    soon = (datetime.now(UTC) + timedelta(minutes=5)).isoformat()
    gone = (datetime.now(UTC) - timedelta(minutes=1)).isoformat()
    assert not expired(soon) and expired(gone)


# --- Jobs -----------------------------------------------------------------------------------------
def test_jobs_page_lists_jobs_and_filters_by_status(fake):
    at = page("3_Jobs.py", fake)
    assert not at.exception, at.exception
    assert html(at).count('class="job"') == 3
    at.selectbox[0].select("failed").run()
    assert html(at).count('class="job"') == 1 and "Broken one" in html(at)


def test_a_long_history_starts_with_the_latest_jobs(fake):
    fake.jobs = [{**fake.jobs[0], "id": f"job-{i}"} for i in range(13)]
    at = page("3_Jobs.py", fake)
    assert html(at).count('class="job"') == 10
    button(at, "Show 3 more").click().run()
    assert html(at).count('class="job"') == 13


def test_rerun_calls_the_api_and_selects_the_new_job(fake):
    at = page("3_Jobs.py", fake)
    at.button(key="quiet:rerun:job-done").click().run()
    assert ("rerun", "job-done") in fake.calls and at.session_state["job_id"] == "job-new"


def test_delete_asks_first_and_is_not_offered_while_active(fake):
    at = page("3_Jobs.py", fake)
    at.button(key="quiet:delete:job-done").click().run()
    assert not any(c[0] == "delete" for c in fake.calls)  # only the question so far
    assert has_button(at, "Keep it")
    at.button(key="danger").click().run()
    assert ("delete", "job-done") in fake.calls
    assert "quiet:delete:job-run" not in keys(at) and "quiet:cancel:job-run" in keys(at)


def test_a_failed_delete_shows_the_reason(fake):
    def refuse(job_id):
        raise ApiError(409, "Cancel the job first")

    fake.delete_job = refuse
    at = page("3_Jobs.py", fake)
    at.button(key="quiet:delete:job-done").click().run()
    at.button(key="danger").click().run()
    assert at.error[0].value == "Cancel the job first" and not at.exception


def test_each_job_opens_where_its_status_belongs(fake):
    at = page("3_Jobs.py", fake)
    assert at.button(key="open:job-done").label == "Open results"
    assert at.button(key="open:job-run").label == "Open progress"
    assert at.button(key="open:job-bad").label == "See what failed"


def test_jobs_page_with_no_jobs_says_so(fake):
    fake.jobs = []
    assert "No jobs here yet" in page("3_Jobs.py", fake).info[0].value


# --- Job Progress ---------------------------------------------------------------------------------
def test_a_running_job_shows_stages_models_and_cancel(fake):
    at = page("4_Job_Progress.py", fake, job_id="job-run")
    assert not at.exception, at.exception
    shown = html(at)
    assert shown.index("Read the table") < shown.index("Train and tune") < shown.index("LightGBM")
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
    [only] = page("5_Results.py", fake).selectbox[0].options
    assert only.startswith("Churn model")
    fake.jobs = [fake.jobs[1]]
    assert "No finished jobs" in page("5_Results.py", fake).info[0].value


@pytest.mark.parametrize("section", SECTIONS)
def test_every_section_renders_without_errors(fake, section):
    at = results(fake, section)
    assert not at.exception, (section, at.exception)
    assert at.radio(key="res_section").options == SECTIONS


def test_overview_shows_the_headline_numbers_and_each_warning_once(fake):
    at = results(fake)
    m = {x.label: x for x in at.metric}
    assert at.header[0].value == "LightGBM won"
    assert m["Test ROC AUC"].value == "0.8600" and m["Took"].value == "9 min 41 s"
    assert m["Test ROC AUC"].delta == "0.3600 better than no model"
    assert [w.value for w in at.warning] == ["CV 0.85 and test 0.86 differ"]  # internal code hidden


def test_sections_fetch_only_what_they_need_and_remember_it(fake):
    at = results(fake, "Leaderboard")
    assert [c[1] for c in fake.calls if c[0] == "result"] == ["leaderboard"]  # nothing else loaded
    at.radio(key="res_section").set_value("Cleaning log").run()
    at.radio(key="res_section").set_value("Leaderboard").run()
    assert [c[1] for c in fake.calls if c[0] == "result"].count("leaderboard") == 1  # memoised


def test_evaluation_draws_the_models_plots_and_metrics(fake):
    at = results(fake, "Evaluation")
    assert len(at.get("plotly_chart")) == 2
    assert '<th scope="row">F1</th><td class="n">0.6000</td><td class="n">0.0000</td>' in html(at)
    at.selectbox(key="res_model:job-done").select("logistic_regression").run()
    assert any(c[1] == "evaluation/logistic_regression" for c in fake.calls if c[0] == "result")


def test_explainability_defaults_to_the_best_and_explains_a_missing_one(fake):
    at = results(fake, "Explainability")
    assert len(at.get("plotly_chart")) == 1
    assert any("SHAP values for tree models" in m.value for m in at.markdown)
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
    assert "bob@example.com" in html(at) and "Broken one" in html(at)  # users, everyone's jobs
    assert [m.value for m in at.metric] == ["2", "3", "4.2 MB", "2 min 0 s"]
    assert len(at.get("plotly_chart")) == 1  # jobs by status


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
    assert "for administrators" in at.info[0].value and "bob@example.com" not in html(at)


# --- Deployments ----------------------------------------------------------------------------------
def test_deploy_shows_the_key_once_with_a_hint_to_copy_it(fake):
    at = results(fake, "Downloads")
    button(at, "Deploy best model").click().run()
    assert ("deploy", "job-done") in fake.calls and not at.exception
    assert at.code[0].value == "amf_secretkeyvalue" and "only once" in at.success[0].value


def test_deployments_page_lists_and_acts(fake):
    at = page("6_Deployments.py", fake)
    assert not at.exception, at.exception
    assert "Churn model" in html(at) and '<td class="n">7</td>' in html(at)
    assert "X-API-Key" in at.code[0].value and "dep-1" in at.code[0].value
    button(at, "Pause").click().run()
    assert ("dep_action", "dep-1", "pause") in fake.calls
    button(at, "Make a new key").click().run()
    assert ("dep_action", "dep-1", "rotate-key") not in fake.calls  # it breaks callers: asks first
    at.button(key="danger").click().run()
    assert at.code[0].value == "amf_newkey" and "only once" in at.success[0].value
    at.button(key="quiet:delete").click().run()
    assert ("dep_delete", "dep-1") not in fake.calls
    at.button(key="danger").click().run()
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
