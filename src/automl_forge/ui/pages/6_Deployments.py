"""Deployed models: endpoint, request count, pause/resume, new key, delete, drift report."""

import streamlit as st

from automl_forge.ui.components.markup import status, status_words, table
from automl_forge.ui.format import ago
from automl_forge.ui.session import confirm, go, guard, page, require_login

page("Deployments")
c = require_login()
ss = st.session_state
st.title("Deployments")

deps = guard(c.deployments)
if not deps:
    st.info("Nothing deployed yet. Open a finished job and choose **Deploy best model**.")
    go("Open results", "pages/5_Results.py", "Results", type="primary")
    st.stop()

jobs = {j["id"]: j["name"] for j in guard(c.list_jobs)}
name = {d["id"]: jobs.get(d["job_id"], d["api_key_prefix"]) for d in deps}
with st.container(key="paper"):
    st.html(
        table(
            ["Model from", "Status", "Requests", "Key starts with", "Created"],
            (
                [
                    name[d["id"]],
                    status(d["status"]),
                    f"{d['request_count']:,}",
                    d["api_key_prefix"],
                    ago(d["created_at"]),
                ]
                for d in deps
            ),
            numbers=(2,),
            kind="wide",
        )
    )

st.header("Manage a deployment")
label = {
    d["id"]: f"{name[d['id']]} ({status_words(d['status']).lower()}, {d['api_key_prefix']})"
    for d in deps
}
pick = st.selectbox("Deployment", list(label), format_func=label.get)
dep = next(d for d in deps if d["id"] == pick)


def new_key() -> None:
    ss["new_key"] = {"id": pick, **c.deployment_action(pick, "rotate-key")}


with st.container(key="bar"):
    action, text = ("resume", "Resume") if dep["status"] == "paused" else ("pause", "Pause")
    if st.button(text):
        guard(c.deployment_action, pick, action)
        st.rerun()
    if st.button("Make a new key"):
        confirm(
            "Make a new key?",
            f"The key that starts with **{dep['api_key_prefix']}** stops working at once. "
            "Every program that uses it needs the new one.",
            "Make a new key",
            "Keep the old key",
            new_key,
            "The old key stopped working.",
        )
    if st.button("Delete", key="quiet:delete"):
        confirm(
            "Delete this deployment?",
            f"The address of **{name[pick]}** stops answering, and its key and request history "
            "are removed for good. The job and its results stay.",
            "Delete deployment",
            "Keep it",
            lambda: c.delete_deployment(pick),
            f"Deleted the deployment of {name[pick]}.",
        )
if (ss.get("new_key") or {}).get("id") == pick:
    st.success("Copy the key now: it is shown only once.")
    st.code(ss["new_key"]["api_key"], language=None)

st.markdown("Send rows to it from any program:")
st.code(
    f"curl -X POST {dep['endpoint']} \\\n"
    '  -H "X-API-Key: <your key>" -H "Content-Type: application/json" \\\n'
    '  -d \'{"rows": [{"column": "value"}]}\'',
    language=None,
)

st.header("Has the data changed?")
st.markdown(
    "A drift report compares the rows sent to the model lately with the rows it learned from. "
    "Big changes mean its scores may no longer hold."
)
days = st.slider("Days to look back", 1, 30, 7)
if st.button("Make a drift report"):
    with st.spinner("Comparing the rows..."):
        report = guard(c.drift, pick, days)
    m1, m2, m3 = st.columns(3)
    m1.metric("Drift", "Yes" if report["dataset_drift"] else "No")
    m2.metric("Columns that moved", f"{report['share_drifted']:.0%}")
    m3.metric("Predictions looked at", f"{report['n_current']:,}")
    if report["drifted_columns"]:
        st.markdown("Moved: " + ", ".join(report["drifted_columns"]))
    st.link_button("Open the full report", report["report_url"])
