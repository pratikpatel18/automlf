"""One row per job: what it is, how it went, and the buttons that act on it (Home and Jobs)."""

from __future__ import annotations

from functools import partial
from typing import Any

import streamlit as st

from automl_forge.ui.api_client import ApiClient
from automl_forge.ui.components.markup import esc, status
from automl_forge.ui.format import ago, duration_text, score_text
from automl_forge.ui.session import confirm, go, guard, nice, open_page

ACTIVE = ("queued", "running")
DONE = ("succeeded", "partial_success")


def row_html(j: dict[str, Any], dataset: str | None) -> str:
    source = f" from {esc(dataset)}" if dataset else ""
    score = f"<b>{score_text(j['best_score'])}</b><span>{esc(nice(j['metric']))}</span>"
    took = f"took {duration_text(j['duration_seconds'])}" if j["duration_seconds"] else ""
    return (
        f'<div class="job"><p><b>{esc(j["name"])}</b>'
        f"<span>{esc(j['target'])}{source}, {esc(j['preset'])}</span></p>"
        f"<p>{status(j['status'])}</p>"
        f"<p>{score if j['best_score'] is not None else ''}</p>"
        f"<p><b>{ago(j['queued_at'])}</b><span>{took}</span></p></div>"
    )


def render(c: ApiClient, jobs: list[dict[str, Any]], datasets: dict[str, str]) -> None:
    rows = st.container(key="job-list")
    for j in jobs:
        jid, name = j["id"], j["name"]
        with rows.container(key=f"job-{jid}"):
            about, main, again, end = st.columns([7, 1.7, 0.9, 0.9], vertical_alignment="center")
        about.html(row_html(j, datasets.get(j["dataset_id"])))
        with main:
            if j["status"] in DONE:
                go("Open results", "pages/5_Results.py", "Results", jid, key=f"open:{jid}",
                   use_container_width=True)  # fmt: skip
            else:
                label = "See what failed" if j["status"] == "failed" else "Open progress"
                go(label, "pages/4_Job_Progress.py", "Job Progress", jid, key=f"open:{jid}",
                   use_container_width=True)  # fmt: skip
        with again:
            if st.button("Rerun", key=f"quiet:rerun:{jid}", help="Start it again, same choices"):
                made = guard(c.rerun_job, jid)
                open_page("pages/4_Job_Progress.py", "Job Progress", made["id"])
        with end:
            if j["status"] in ACTIVE:
                if st.button("Cancel", key=f"quiet:cancel:{jid}"):
                    guard(c.cancel_job, jid)
                    st.toast("Cancel requested. It stops within a few seconds.")
            elif st.button("Delete", key=f"quiet:delete:{jid}"):
                confirm(
                    "Delete this job?",
                    f"This removes **{name}**, its results and its files for good.",
                    "Delete job",
                    "Keep it",
                    partial(c.delete_job, jid),
                    f"Deleted {name}.",
                )
