"""Admin: users, everyone's jobs, platform numbers. The API enforces the role; this page only
hides itself from people who would get a 403 anyway."""

import plotly.graph_objects as go
import streamlit as st

from automl_forge.ui.components import plots
from automl_forge.ui.components.markup import status, status_words, table
from automl_forge.ui.format import ago, duration_text
from automl_forge.ui.session import guard, page, require_login

page("Admin")
c = require_login()
st.title("Admin")

if st.session_state["me"]["role"] != "admin":
    st.info("This page is for administrators.")
    st.stop()

users_tab, jobs_tab, stats_tab = st.tabs(["Users", "Jobs", "Platform"])

with users_tab:
    users = guard(c.admin_users)
    st.html(
        table(
            ["Email", "Role", "Can sign in", "Joined"],
            (
                [
                    u["email"],
                    u["role"].capitalize(),
                    ("Locked for now" if u["locked_until"] else "Yes") if u["is_active"] else "No",
                    ago(u["created_at"]),
                ]
                for u in users
            ),
            kind="wide",
        )
    )
    st.header("Change a user")
    by_email = {u["email"]: u for u in users}
    pick = by_email[st.selectbox("User", list(by_email))]
    with st.container(key="bar"):
        label = "Deactivate" if pick["is_active"] else "Activate"
        if st.button(f"{label} this user"):
            guard(c.admin_patch_user, pick["id"], is_active=not pick["is_active"])
            st.rerun()
        to = "user" if pick["role"] == "admin" else "admin"
        if st.button(f"Make this user an {to}" if to == "admin" else "Make this an ordinary user"):
            guard(c.admin_patch_user, pick["id"], role=to)
            st.rerun()

with jobs_tab:
    show = st.selectbox(
        "Show",
        ["all", "queued", "running", "succeeded", "partial_success", "failed", "cancelled"],
        format_func=lambda s: "All jobs" if s == "all" else status_words(s),
    )
    jobs = guard(c.admin_jobs, None if show == "all" else show)
    if jobs:
        st.html(
            table(
                ["Job", "Status", "Predicts", "Took", "Started"],
                (
                    [
                        j["name"],
                        status(j["status"]),
                        j["target"],
                        duration_text(j["duration_seconds"]),
                        ago(j["queued_at"]),
                    ]
                    for j in jobs
                ),
                numbers=(3,),
                kind="wide",
            )
        )
    else:
        st.info("No jobs here.")

with stats_tab:
    s = guard(c.admin_stats)
    a, b, d, e = st.columns(4)
    a.metric("Users", s["users"], f"{s['active_users']} active", delta_color="off")
    b.metric("Datasets", s["datasets"])
    d.metric("Storage", f"{s['storage_bytes'] / 1e6:,.1f} MB")
    e.metric("Average job", duration_text(s["avg_job_seconds"]))
    counts = s["jobs_by_status"]
    chart, _ = st.columns(2)
    with chart:
        fig = go.Figure(
            go.Bar(x=list(counts.values()), y=[status_words(k) for k in counts], orientation="h"),
            {"template": "plotly_white", "title": "Jobs by status"},
        )
        plots.show(fig, "jobs_by_status")
