"""Job progress: the ten stages and, while training, one row per algorithm."""

from __future__ import annotations

from typing import Any

import pandas as pd
import streamlit as st

DONE = ("succeeded", "failed", "skipped")


def fraction(status: dict[str, Any]) -> float:
    stages = status["stages"]
    return sum(s["status"] in DONE for s in stages) / len(stages) if stages else 0.0


def stage_rows(status: dict[str, Any]) -> list[dict[str, Any]]:
    out = []
    for s in status["stages"]:
        note = s.get("message") or ""
        if s["status"] == "running" and s.get("progress"):
            note = f"{s['progress']:.0%} {note}".strip()
        secs = s.get("duration_seconds")
        out.append(
            {
                "stage": s["stage"],
                "status": s["status"],
                "time (s)": f"{secs:.1f}" if secs else "",
                "note": note,
            }
        )
    return out


def model_rows(status: dict[str, Any]) -> list[dict[str, Any]]:
    return [
        {
            "algorithm": m["algorithm_key"],
            "status": m["status"],
            "trials": m["trials_done"],
            "score": m["cv_mean"] if m["cv_mean"] is not None else m.get("best_cv_so_far"),
        }
        for m in status["models"]
    ]


def render(status: dict[str, Any]) -> None:
    st.progress(fraction(status), text=f"{status['status']}: {status['elapsed_seconds']:.0f} s")
    st.dataframe(pd.DataFrame(stage_rows(status)), hide_index=True, use_container_width=True)
    if status["models"]:
        st.subheader("Models")
        st.dataframe(pd.DataFrame(model_rows(status)), hide_index=True, use_container_width=True)
