"""Live progress of one job: stages, per-model tries, Cancel. Refreshes every 2 seconds."""

import streamlit as st

from automl_forge.ui.components import stage_tracker
from automl_forge.ui.components.job_list import ACTIVE, DONE
from automl_forge.ui.components.markup import status_words
from automl_forge.ui.format import duration_text, score_text
from automl_forge.ui.session import cached, go, guard, names, nice, page, require_login

page("Job Progress")
c = require_login()
jobs = guard(c.list_jobs)
if not jobs:
    st.title("Job progress")
    st.info("No jobs yet.")
    go("New job", "pages/2_New_Job.py", "New Job", type="primary")
    st.stop()

ids = [j["id"] for j in jobs]
label = {j["id"]: f"{j['name']} ({status_words(j['status']).lower()})" for j in jobs}
current = st.session_state.get("job_id")
with st.container(key="bar"):
    st.title("Job progress")
    pick = st.selectbox(
        "Job", ids, index=ids.index(current) if current in ids else 0, format_func=label.get
    )
st.session_state["job_id"] = pick
chosen = next(j for j in jobs if j["id"] == pick)
active = chosen["status"] in ACTIVE


def live() -> None:
    status = guard(c.job_status, pick)
    if active:
        config = cached(f"{pick}:config", lambda: c.get_job(pick)["config"])
        budget = config.get("tuning", {}).get("budget_minutes")
        st.progress(
            stage_tracker.fraction(status),
            text=f"**{stage_tracker.step_text(status)}**. "
            f"{duration_text(status['elapsed_seconds'])} so far"
            + (f", with a budget of {budget} min for tuning." if budget else "."),
        )
        if status["status"] not in ACTIVE:
            st.rerun()  # it just finished: redraw the whole page with the outcome
        if st.button("Cancel job"):
            guard(c.cancel_job, pick)
            st.info("Cancel requested. It stops within a few seconds.")
    stage_tracker.render(status, names(), nice(chosen["metric"]))


with st.container(key="paper"):
    if not active:
        job = guard(c.get_job, pick)
        if job["status"] in DONE:
            if job["status"] == "partial_success":
                st.warning("Some models failed; the others finished. The results say which.")
            st.success(
                f"Done in {duration_text(job['duration_seconds'])}. Best score: "
                f"{score_text(job['best_score'])} ({nice(job['metric'])} on the test rows)."
            )
            go(
                "Open results",
                "pages/5_Results.py",
                "Results",
                pick,
                key="to_results",
                type="primary",
            )
        else:
            if job["status"] == "failed":
                st.error(job["error"] or "The job failed.")
            else:
                st.warning("This job was cancelled.")
            go("Back to jobs", "pages/3_Jobs.py", "Jobs", key="to_jobs")
    st.fragment(run_every=2 if active else None)(live)()
