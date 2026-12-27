"""Job progress: ten stages and, while training, one row per model."""

from __future__ import annotations

from typing import Any

import streamlit as st

from automl_forge.ui.components.markup import Html, esc, table
from automl_forge.ui.components.markup import status as badge
from automl_forge.ui.format import duration_text, score_text

DONE = ("succeeded", "failed", "skipped", "cancelled")
STAGES = {  # pipeline stage -> what it does
    "load": "Read the table",
    "profile": "Explore the data",
    "clean": "Clean the table",
    "split": "Set the test rows aside",
    "preprocess": "Prepare the columns",
    "train": "Train and tune the models",
    "compare": "Score them on the test rows",
    "explain": "Explain the predictions",
    "report": "Write the report",
    "package": "Pack the ZIP",
}


def fraction(status: dict[str, Any]) -> float:
    stages = status["stages"]
    return sum(s["status"] in DONE for s in stages) / len(stages) if stages else 0.0


def step_text(status: dict[str, Any]) -> str:
    """Where the job is, for example "Step 6 of 10: train and tune the models"."""
    stages = status["stages"]
    now = next((i for i, s in enumerate(stages) if s["status"] not in DONE), None)
    if status["status"] == "queued":
        return "Waiting for a free worker"
    if now is None:
        return "Finishing"
    words = STAGES.get(stages[now]["stage"], stages[now]["stage"])
    return f"Step {now + 1} of {len(stages)}: {words[0].lower()}{words[1:]}"


def stage_rows(status: dict[str, Any]) -> list[list[Any]]:
    out = []
    for s in status["stages"]:
        secs, note = s.get("duration_seconds"), s.get("message") or ""
        if s["stage"] == "train" and (models := status["models"]):
            note = f"{sum(m['status'] in DONE for m in models)} of {len(models)} models done"
        name = esc(STAGES.get(s["stage"], s["stage"]))
        step = Html(f'{name}<p class="soft">{esc(note)}</p>' if note else name)
        out.append([step, badge(s["status"]), "" if secs is None else duration_text(secs)])
    return out


def model_rows(status: dict[str, Any], names: dict[str, str] | None = None) -> list[list[Any]]:
    n = names or {}
    return [
        [
            n.get(m["algorithm_key"], m["algorithm_key"]),
            badge(m["status"]),
            m["trials_done"],
            score_text(m["cv_mean"] if m["cv_mean"] is not None else m.get("best_cv_so_far")),
        ]
        for m in status["models"]
    ]


def render(status: dict[str, Any], names: dict[str, str] | None, metric: str) -> None:
    left, right = st.columns([7, 6], gap="large")
    with left:
        st.header("Steps")
        st.html(table(["Step", "Status", "Time"], stage_rows(status), numbers=(2,)))
    if status["models"]:
        with right:
            st.header("Models")
            st.html(
                table(
                    ["Model", "Status", "Tries", f"Best {metric}"],
                    model_rows(status, names),
                    numbers=(2, 3),
                )
            )
            st.caption("The score is from cross-validation on the training rows.")
