"""Live progress of one job: stages, per-model trials, Cancel. Refreshes every 2 seconds."""

import streamlit as st

from automl_forge.ui.components import stage_tracker
from automl_forge.ui.session import go, guard, require_login

ACTIVE = ("queued", "running")

st.set_page_config(page_title="Job Progress - AutoML Forge", layout="wide")
c = require_login()
st.title("Job Progress")

jobs = guard(c.list_jobs)
if not jobs:
    st.info("No jobs yet. Start one on the New Job page.")
    st.stop()
ids = [j["id"] for j in jobs]
label = {j["id"]: f"{j['name']} ({j['status']})" for j in jobs}
current = st.session_state.get("job_id")
pick = st.selectbox(
    "Job", ids, index=ids.index(current) if current in ids else 0, format_func=label.get
)
st.session_state["job_id"] = pick
active = next(j for j in jobs if j["id"] == pick)["status"] in ACTIVE


def live() -> None:
    status = guard(c.job_status, pick)
    stage_tracker.render(status)
    if status["status"] in ACTIVE:
        if st.button("Cancel job"):
            guard(c.cancel_job, pick)
            st.info("Cancel requested. It stops within a few seconds.")
    elif active:
        st.rerun()  # it just finished: redraw the whole page with the outcome


st.fragment(run_every=2 if active else None)(live)()

if not active:
    job = guard(c.get_job, pick)
    if job["status"] in ("succeeded", "partial_success"):
        if job["status"] == "partial_success":
            st.warning("Some models failed; the others finished. The results say which.")
        st.success(f"Done. Best score: {job['best_score']:.4f} ({job['metric']}).")
        go("Open results", "pages/5_Results.py", "Results", pick, key="to_results")
    elif job["status"] == "failed":
        st.error(job["error"] or "The job failed.")
    else:
        st.warning("This job was cancelled.")
