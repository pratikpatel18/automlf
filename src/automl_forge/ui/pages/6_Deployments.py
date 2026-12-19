"""Deployed models: endpoint, request count, pause/resume, new key, delete, drift report."""

import pandas as pd
import streamlit as st

from automl_forge.ui.session import guard, require_login

st.set_page_config(page_title="Deployments - AutoML Forge", layout="wide")
c = require_login()
st.title("Deployments")

deps = guard(c.deployments)
if not deps:
    st.info("Nothing deployed yet. Open a finished job on the Results page and click Deploy.")
    st.stop()

st.dataframe(
    pd.DataFrame(
        [
            {
                "status": d["status"],
                "key": d["api_key_prefix"] + "…",
                "requests": d["request_count"],
                "created": d["created_at"][:16].replace("T", " "),
                "endpoint": d["endpoint"],
            }
            for d in deps
        ]
    ),
    hide_index=True,
    use_container_width=True,
)
label = {d["id"]: f"{d['api_key_prefix']}… ({d['status']})" for d in deps}
pick = st.selectbox("Deployment", list(label), format_func=label.get)
dep = next(d for d in deps if d["id"] == pick)

st.code(
    f"curl -X POST {dep['endpoint']} \\\n"
    '  -H "X-API-Key: <your key>" -H "Content-Type: application/json" \\\n'
    '  -d \'{"rows": [{"column": "value"}]}\'',
    language="bash",
)
a, b, d = st.columns(3)
with a:
    action, text = ("resume", "Resume") if dep["status"] == "paused" else ("pause", "Pause")
    if st.button(text):
        guard(c.deployment_action, pick, action)
        st.rerun()
with b:
    if st.button("Make a new key"):
        key = guard(c.deployment_action, pick, "rotate-key")["api_key"]
        st.warning("The old key stopped working. Copy the new one now; it is shown only once.")
        st.code(key, language=None)
with d:
    if st.checkbox("I understand", key=f"del:{pick}") and st.button("Delete deployment"):
        guard(c.delete_deployment, pick)
        st.rerun()

st.subheader("Drift")
st.caption("Compares what the model was asked in the last days with the data it was trained on.")
days = st.slider("Days to look back", 1, 30, 7)
if st.button("Make a drift report"):
    report = guard(c.drift, pick, days)
    m1, m2, m3 = st.columns(3)
    m1.metric("Drift", "Yes" if report["dataset_drift"] else "No")
    m2.metric("Columns that moved", f"{report['share_drifted']:.0%}")
    m3.metric("Predictions looked at", report["n_current"])
    if report["drifted_columns"]:
        st.write("Moved: " + ", ".join(report["drifted_columns"]))
    st.link_button("Open the full report", report["report_url"])
