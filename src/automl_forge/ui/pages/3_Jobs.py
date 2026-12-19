"""Job history: open progress or results, rerun, cancel, delete."""

import pandas as pd
import streamlit as st

from automl_forge.ui.format import duration_text
from automl_forge.ui.session import go, guard, require_login

STATUSES = ["queued", "running", "succeeded", "partial_success", "failed", "cancelled"]
ACTIVE = ("queued", "running")

st.set_page_config(page_title="Jobs - AutoML Forge", layout="wide")
c = require_login()
st.title("Jobs")

shown = st.selectbox("Show", ["all", *STATUSES])
jobs = guard(c.list_jobs, None if shown == "all" else shown)
if not jobs:
    st.info("No jobs here yet. Start one on the New Job page.")
    st.stop()

st.dataframe(
    pd.DataFrame(
        [
            {
                "name": j["name"],
                "status": j["status"],
                "target": j["target"],
                "preset": j["preset"],
                "best score": j["best_score"],
                "took": duration_text(j["duration_seconds"]),
                "queued": j["queued_at"][:19].replace("T", " "),
            }
            for j in jobs
        ]
    ),
    hide_index=True,
    use_container_width=True,
)

ids = [j["id"] for j in jobs]
label = {
    j["id"]: f"{j['name']} ({j['status']}, {j['queued_at'][:16].replace('T', ' ')})" for j in jobs
}
current = st.session_state.get("job_id")
pick = st.selectbox(
    "Job", ids, index=ids.index(current) if current in ids else 0, format_func=label.get
)
st.session_state["job_id"] = pick
job = next(j for j in jobs if j["id"] == pick)
active = job["status"] in ACTIVE

a, b, d, e = st.columns(4)
with a:
    go("Open progress", "pages/4_Job_Progress.py", "Job Progress", pick, key="to_progress")
with b:
    if job["status"] in ("succeeded", "partial_success"):
        go("Open results", "pages/5_Results.py", "Results", pick, key="to_results")
with d:
    if st.button("Rerun with the same choices"):
        made = guard(c.rerun_job, pick)
        st.session_state["job_id"] = made["id"]
        st.success("Started a new job with the same choices. Open its progress above.")
with e:
    if active and st.button("Cancel job"):
        guard(c.cancel_job, pick)
        st.info("Cancel requested. It stops within a few seconds.")

with st.expander("Delete this job"):
    if active:
        st.info("Cancel the job before deleting it.")
    else:
        st.warning("This removes the job's results and files for good.")
        if st.checkbox("I understand", key=f"del:{pick}") and st.button("Delete job"):
            guard(c.delete_job, pick)
            st.session_state.pop("job_id", None)
            st.rerun()
