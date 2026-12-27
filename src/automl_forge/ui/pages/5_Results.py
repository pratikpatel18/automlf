"""Results of a finished job in eight sections (PROJECT_SPECS FR-10.2)."""

import json
from typing import Any

import pandas as pd
import streamlit as st

from automl_forge.ui.api_client import ApiError
from automl_forge.ui.components import eda_view, leaderboard, plan_view, plots
from automl_forge.ui.components.job_list import DONE
from automl_forge.ui.components.markup import table
from automl_forge.ui.format import ago, duration_text, expired, score_text
from automl_forge.ui.session import cached, go, guard, names, nice, page, require_login, show_error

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
METHODS = {
    "shap_tree": "SHAP values for tree models",
    "shap_linear": "SHAP values for linear models",
    "shap_kernel": "SHAP values, estimated by sampling",
    "permutation": "how much the score drops when a column is shuffled",
}
CHARTS = [  # heading, how the chart names start; the first group also takes any other chart
    ("What the model relies on", ("global", "beeswarm")),
    ("How one column moves the prediction", ("dependence",)),
    ("Single predictions", ("local",)),
]

page("Results")
c = require_login()
ss = st.session_state
jobs = [j for j in guard(c.list_jobs) if j["status"] in DONE]
if not jobs:
    st.title("Results")
    st.info("No finished jobs yet. A running job shows its steps on the Job Progress page.")
    go("Open job progress", "pages/4_Job_Progress.py", "Job Progress")
    st.stop()
ids = [j["id"] for j in jobs]
label = {j["id"]: f"{j['name']}  \u00b7  {ago(j['queued_at'])}" for j in jobs}
current = ss.get("job_id")
with st.container(key="bar-job"):
    st.title("Results")
    jid = st.selectbox(
        "Job", ids, index=ids.index(current) if current in ids else 0, format_func=label.get
    )
ss["job_id"] = jid
# only the chosen section is fetched and drawn: eight eager tabs would redraw every chart per click
folder = st.container(key="folder")
section = folder.radio(
    "Section", SECTIONS, horizontal=True, key="res_section", label_visibility="collapsed"
)


def get(what: str, **kw: Any) -> Any:
    return cached(f"{jid}:{what}:{kw}", lambda: c.result(jid, what, **kw))


def show(section: str) -> None:
    """Button callback: opens another section of this page."""
    ss["res_section"] = section


# the log is the yellow sheet and the download the pink one (style.css)
paper = {"Cleaning log": "paper-log", "Downloads": "paper-zip"}.get(section, "paper")
with folder, st.container(key=paper):
    if section == "Overview":
        job = cached(f"{jid}:job", lambda: c.get_job(jid))
        lb = get("leaderboard")
        best, base = lb["items"][0], lb["baseline"]["test_score"]
        gain = (best["test_score"] - base) * (1 if lb["greater_is_better"] else -1)
        st.header(f"{nice(best['algorithm_key'])} won")
        st.markdown(
            f"It predicts **{job['target']}** and was chosen by cross-validation. "
            "The test score comes from rows no model has seen."
        )
        a, b, d = st.columns(3)
        a.metric(
            f"Test {nice(lb['metric'])}",
            score_text(best["test_score"]),
            f"{score_text(abs(gain))} {'better' if gain >= 0 else 'worse'} than no model",
            delta_color="off",
        )
        b.metric(
            "Cross-validation",
            score_text(best["cv_mean"]),
            f"\u00b1 {score_text(best['cv_std'])}",
            delta_color="off",
        )
        d.metric(
            "Took",
            duration_text(job["duration_seconds"]),
            f"{job['preset']} preset",
            delta_color="off",
        )
        seen: set[str] = set()
        for w in [*job["warnings"], *lb.get("warnings", [])]:
            text = plan_view.warning_text(w) if isinstance(w, dict) else str(w)
            if text not in seen:
                seen.add(text)
                st.warning(text)
        if job["status"] == "partial_success":
            st.warning(f"{len(lb['failed'])} model(s) failed; see the Leaderboard section.")
        with st.container(key="bar"):
            st.button("Get the ZIP", type="primary", on_click=show, args=("Downloads",))
            st.button("Read the decision log", on_click=show, args=("Cleaning log",))
            st.button("Compare the models", on_click=show, args=("Leaderboard",))
        with st.expander("Every option this job used (JSON)"):
            st.json(job["config"])

    elif section == "EDA":
        eda_view.render_full(get("eda"), key=f"eda:{jid}")

    elif section == "Cleaning log":
        log = get("cleaning-log")
        who = {"All": None, "You": "user", "Auto": "auto", "System": "system"}
        with st.container(key="bar"):
            by = who[st.radio("Decided by", list(who), horizontal=True)]
            st.download_button(
                "Download as JSON",
                json.dumps(log, indent=2, default=str),
                "cleaning_audit_log.json",
                "application/json",
            )
        shown = [e for e in log if by in (None, e["decided_by"])]
        if shown:
            st.html(plan_view.log_sheet(shown, nice))
        else:
            st.info("No decisions here for this job.")

    elif section == "Plan & pipelines":
        plan_view.render_resolved(get("plan"), nice)

    elif section == "Leaderboard":
        leaderboard.render(get("leaderboard"), names())

    elif section in ("Evaluation", "Explainability"):
        lb = get("leaderboard")
        algos = [it["algorithm_key"] for it in lb["items"]]
        labels = names()  # captured: format_func also runs outside the page run
        algo = st.selectbox(
            "Model", algos, format_func=lambda k: labels.get(k, k), key=f"res_model:{jid}"
        )
        if section == "Evaluation":
            ev = get(f"evaluation/{algo}")
            plots.grid(ev["plots"], f"ev:{jid}:{algo}")
            st.header("Every metric on the test rows")
            none = lb["baseline"]["test_metrics"]
            st.html(
                table(
                    ["Metric", "This model", "No model"],
                    (
                        [nice(k), score_text(v), score_text(none.get(k))]
                        for k, v in ev["test_metrics"].items()
                    ),
                    numbers=(1, 2),
                )
            )
        else:
            ex = cached(
                f"{jid}:ex:{algo}",
                lambda: c.result(jid, "explainability", algorithm_key=algo),
                missing_ok=True,
            )
            if ex is None:
                st.info(
                    "No explanation for this model: explainability was off or limited to the best."
                )
            else:
                st.markdown(
                    f"Measured with {METHODS.get(ex['method'], ex['method'])}. "
                    "It shows what the model relies on, not cause and effect."
                )
                for w in ex.get("warnings", []):
                    st.warning(w["message"] if isinstance(w, dict) else str(w))
                named = tuple(s for _, starts in CHARTS[1:] for s in starts)
                for i, (title, starts) in enumerate(CHARTS):
                    group = {
                        k: ex["plots"][k]
                        for k in sorted(ex["plots"], key=lambda k: not k.startswith("global"))
                        if k.startswith(starts) or (i == 0 and not k.startswith(named))
                    }
                    if group:
                        st.header(title)
                        plots.grid(group, f"ex:{jid}:{algo}")
                with st.expander("See the numbers"):
                    st.dataframe(
                        pd.DataFrame(ex["top_features"]).rename(
                            columns={
                                "rank": "Rank",
                                "feature": "Column",
                                "mean_abs_shap": "Average effect",
                            }
                        ),
                        hide_index=True,
                        use_container_width=True,
                    )

    else:  # Downloads
        links: dict[str, Any] = ss.setdefault("links", {})

        def file_link(title: str, key: str, what: str, main: bool = False, **kw: Any) -> None:
            """A link is made on click only: each download call is counted and audited."""
            kind: Any = "primary" if main else "secondary"
            got = links.get(key)
            if got and not expired(got["expires_at"]):
                st.link_button(f"Download {title}", got["url"], type=kind)
                if "sha256" in got:
                    st.caption(f"{got['size_bytes'] / 1e6:.2f} MB. SHA-256 `{got['sha256']}`")
                return
            if got:
                st.caption("That link expired. Get a new one.")
            if st.button(f"Get {title}", key=f"get:{key}", type=kind):
                try:
                    links[key] = c.result(jid, what, **kw)
                except ApiError as exc:
                    if exc.status == 404:
                        st.info(f"No {title} for this job.")
                    else:
                        show_error(exc)
                    return
                st.rerun()

        st.header("The ZIP you keep")
        st.markdown(
            "The tested model with the code to run it anywhere, the plan, the decision log, "
            "the report and the cleaned data. Use it without this app."
        )
        file_link("ZIP", f"{jid}:zip", "download", main=True)
        report, deploy = st.columns(2, gap="large")
        with report:
            st.header("Report")
            st.markdown(
                "One document with the data, the decisions, the scores and the explanations."
            )
            file_link("HTML report", f"{jid}:html", "report", format="html")
            file_link("PDF report", f"{jid}:pdf", "report", format="pdf")
        with deploy:
            st.header("Deploy")
            st.markdown("Serve the best model at a web address, with its own API key.")
            if st.button("Deploy best model"):
                made = guard(c.deploy_job, jid)
                ss["new_key"] = {"id": made["deployment_id"], "job_id": jid, **made}
            new = ss.get("new_key") or {}
            if new.get("job_id") == jid:
                st.success("Deployed. Copy the key now: it is shown only once.")
                st.code(new["api_key"], language=None)
                go(
                    "Open Deployments",
                    "pages/6_Deployments.py",
                    "Deployments",
                    key="to_deployments",
                )
        with st.expander("All files"):
            st.html(
                table(
                    ["File", "Kind", "Size"],
                    (
                        [f["name"], f["kind"], f"{(f['size_bytes'] or 0) / 1024:,.0f} KB"]
                        for f in get("artifacts")
                    ),
                    numbers=(2,),
                )
            )
