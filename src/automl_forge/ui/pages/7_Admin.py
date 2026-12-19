"""Admin: users, everyone's jobs, platform numbers. The API enforces the role; this page only
hides itself from people who would get a 403 anyway."""

import pandas as pd
import streamlit as st

from automl_forge.ui.format import duration_text
from automl_forge.ui.session import guard, require_login

st.set_page_config(page_title="Admin - AutoML Forge", layout="wide")
c = require_login()
st.title("Admin")

if guard(c.me)["role"] != "admin":
    st.info("This page is for administrators.")
    st.stop()

users_tab, jobs_tab, stats_tab = st.tabs(["Users", "Jobs", "Platform"])

with users_tab:
    users = guard(c.admin_users)
    st.dataframe(
        pd.DataFrame(
            [
                {
                    "email": u["email"],
                    "role": u["role"],
                    "active": u["is_active"],
                    "locked until": (u["locked_until"] or "")[:19].replace("T", " "),
                    "joined": u["created_at"][:10],
                }
                for u in users
            ]
        ),
        hide_index=True,
        use_container_width=True,
    )
    by_email = {u["email"]: u for u in users}
    pick = by_email[st.selectbox("User", list(by_email))]
    a, b = st.columns(2)
    with a:
        label = "Deactivate" if pick["is_active"] else "Activate"
        if st.button(f"{label} this user"):
            guard(c.admin_patch_user, pick["id"], is_active=not pick["is_active"])
            st.rerun()
    with b:
        to = "user" if pick["role"] == "admin" else "admin"
        if st.button(f"Make this user an {to}" if to == "admin" else "Make this an ordinary user"):
            guard(c.admin_patch_user, pick["id"], role=to)
            st.rerun()

with jobs_tab:
    status = st.selectbox(
        "Status", ["all", "queued", "running", "succeeded", "failed", "cancelled"]
    )
    jobs = guard(c.admin_jobs, None if status == "all" else status)
    st.dataframe(
        pd.DataFrame(
            [
                {
                    "name": j["name"],
                    "status": j["status"],
                    "target": j["target"],
                    "took": duration_text(j["duration_seconds"]),
                    "queued": j["queued_at"][:19].replace("T", " "),
                }
                for j in jobs
            ]
        ),
        hide_index=True,
        use_container_width=True,
    )

with stats_tab:
    s = guard(c.admin_stats)
    a, b, d, e = st.columns(4)
    a.metric("Users", s["users"], f"{s['active_users']} active")
    b.metric("Datasets", s["datasets"])
    d.metric("Storage", f"{s['storage_bytes'] / 1e6:.1f} MB")
    e.metric("Average job", duration_text(s["avg_job_seconds"]))
    st.bar_chart(pd.Series(s["jobs_by_status"], name="jobs"))
