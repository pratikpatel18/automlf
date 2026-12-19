"""Results of a finished job in eight sections (PROJECT_SPECS FR-10.2)."""

from typing import Any

import pandas as pd
import streamlit as st

from automl_forge.ui.api_client import ApiError
from automl_forge.ui.components import eda_view, leaderboard, plan_view, plots
from automl_forge.ui.format import duration_text, expired
from automl_forge.ui.session import cached, go, guard, require_login, show_error

DONE = ("succeeded", "partial_success")
SECTIONS = [
    "Overview",
    "EDA",
    "Cleaning log",
    "Plan & pipelines",
    "Leaderboard",
    "Evaluation",
    "Explainability",
    "Downloads",
]

st.set_page_config(page_title="Results - AutoML Forge", layout="wide")
c = require_login()
st.title("Results")

jobs = [j for j in guard(c.list_jobs) if j["status"] in DONE]
if not jobs:
    st.info("No finished jobs yet. Watch a running job on the Job Progress page.")
    st.stop()
ids = [j["id"] for j in jobs]
label = {j["id"]: f"{j['name']} ({j['queued_at'][:16].replace('T', ' ')})" for j in jobs}
current = st.session_state.get("job_id")
jid = st.selectbox(
    "Job", ids, index=ids.index(current) if current in ids else 0, format_func=label.get
)
st.session_state["job_id"] = jid
# only the chosen section is fetched and drawn: eight eager tabs would redraw every chart per click
section = st.radio(
    "Section", SECTIONS, horizontal=True, key="res_section", label_visibility="collapsed"
)


def get(what: str, **kw: Any) -> Any:
    return cached(f"{jid}:{what}:{kw}", lambda: c.result(jid, what, **kw))


if section == "Overview":
    job = cached(f"{jid}:job", lambda: c.get_job(jid))
    lb = get("leaderboard")
    best = lb["items"][0]
    a, b, d, e = st.columns(4)
    a.metric("Best model", best["algorithm_key"])
    b.metric(
        f"Test {lb['metric']}",
        f"{best['test_score']:.4f}",
        f"{best['test_score'] - lb['baseline']['test_score']:+.4f} vs baseline",
    )
    d.metric("Cross-validation", f"{best['cv_mean']:.4f} ± {best['cv_std']:.4f}")
    e.metric("Took", duration_text(job["duration_seconds"]))
    st.caption(f"{job['task_type']} · target {job['target']} · preset {job['preset']}")
    seen: set[str] = set()
    for w in [*job["warnings"], *lb.get("warnings", [])]:
        text = plan_view.warning_text(w) if isinstance(w, dict) else str(w)
        if text not in seen:
            seen.add(text)
            st.warning(text)
    if job["status"] == "partial_success":
        st.warning(f"{len(lb['failed'])} model(s) failed; see the Leaderboard section.")
    with st.expander("The Menu Card choices this job used"):
        st.json(job["config"])

elif section == "EDA":
    eda_view.render_full(get("eda"), key=f"eda:{jid}")

elif section == "Cleaning log":
    log = get("cleaning-log")
    st.caption("Every decision, who made it (you, the app's rules, or the system) and why.")
    st.dataframe(pd.DataFrame(log), hide_index=True, use_container_width=True)

elif section == "Plan & pipelines":
    plan_view.render_resolved(get("plan"))

elif section == "Leaderboard":
    leaderboard.render(get("leaderboard"))

elif section in ("Evaluation", "Explainability"):
    lb = get("leaderboard")
    algos = [it["algorithm_key"] for it in lb["items"]]
    algo = st.selectbox("Model", algos, key=f"res_model:{jid}")
    if section == "Evaluation":
        ev = get(f"evaluation/{algo}")
        st.dataframe(pd.DataFrame([ev["test_metrics"]]), hide_index=True, use_container_width=True)
        plots.grid(ev["plots"], f"ev:{jid}:{algo}")
    else:
        ex = cached(
            f"{jid}:ex:{algo}",
            lambda: c.result(jid, "explainability", algorithm_key=algo),
            missing_ok=True,
        )
        if ex is None:
            st.info("No explanation for this model: explainability was off or limited to the best.")
        else:
            st.caption(
                f"Method: {ex['method']} · features: {ex['feature_space']}. "
                "Importance describes what the model relies on, not cause and effect."
            )
            for w in ex.get("warnings", []):
                st.warning(w["message"] if isinstance(w, dict) else str(w))
            plots.grid(ex["plots"], f"ex:{jid}:{algo}")
            with st.expander("Top features"):
                st.dataframe(
                    pd.DataFrame(ex["top_features"]), hide_index=True, use_container_width=True
                )

else:  # Downloads
    links: dict[str, Any] = st.session_state.setdefault("links", {})

    def link_button(title: str, key: str, what: str, **kw: Any) -> None:
        """A link is made on click only: each download call is counted and audited."""
        if st.button(f"Get {title}", key=f"get:{key}"):
            try:
                links[key] = c.result(jid, what, **kw)
            except ApiError as exc:
                if exc.status == 404:
                    st.info(f"No {title} for this job.")
                else:
                    show_error(exc)
        got = links.get(key)
        if got and expired(got["expires_at"]):
            st.caption("That link expired. Get a new one.")
        elif got:
            st.link_button(f"Download {title}", got["url"])
            if "sha256" in got:
                st.caption(f"SHA-256 `{got['sha256']}` · {got['size_bytes'] / 1e6:.2f} MB")

    st.subheader("Model package (ZIP)")
    st.caption("Model, inference kit, cleaned data, report and the plan, ready to run anywhere.")
    link_button("ZIP", f"{jid}:zip", "download")
    st.subheader("Report")
    link_button("HTML report", f"{jid}:html", "report", format="html")
    link_button("PDF report", f"{jid}:pdf", "report", format="pdf")
    st.subheader("Deploy")
    st.caption("Serve the best model as a prediction endpoint with its own API key.")
    if st.button("Deploy best model"):
        made = guard(c.deploy_job, jid)
        st.session_state["new_key"] = {"id": made["deployment_id"], **made}
    shown = st.session_state.get("new_key")
    if shown:
        st.success("Deployed. Copy the key now: it is shown only once.")
        st.code(shown["api_key"], language=None)
        go("Open Deployments", "pages/6_Deployments.py", "Deployments", key="to_deployments")
    with st.expander("All files"):
        files = get("artifacts")
        st.dataframe(
            pd.DataFrame(
                [
                    {
                        "kind": f["kind"],
                        "name": f["name"],
                        "size (KB)": round((f["size_bytes"] or 0) / 1024, 1),
                    }
                    for f in files
                ]
            ),
            hide_index=True,
            use_container_width=True,
        )
