"""Job history: open progress or results, rerun, cancel, delete."""

import streamlit as st

from automl_forge.ui.components import job_list
from automl_forge.ui.components.markup import status_words
from automl_forge.ui.session import go, guard, page, require_login

STATUSES = ["queued", "running", "succeeded", "partial_success", "failed", "cancelled"]
PAGE = 10

page("Jobs")
c = require_login()
with st.container(key="bar"):
    st.title("Jobs")
    go("New job", "pages/2_New_Job.py", "New Job", type="primary")

shown = st.selectbox(
    "Show", ["all", *STATUSES], format_func=lambda s: "All jobs" if s == "all" else status_words(s)
)
jobs = guard(c.list_jobs, None if shown == "all" else shown)
if not jobs:
    st.info("No jobs here yet. Start one with **New job**.")
    st.stop()

many = st.session_state.setdefault("jobs_shown", PAGE)
job_list.render(c, jobs[:many], {d["id"]: d["name"] for d in guard(c.list_datasets)})
if len(jobs) > many and st.button(f"Show {min(PAGE, len(jobs) - many)} more"):
    st.session_state["jobs_shown"] = many + PAGE
    st.rerun()
