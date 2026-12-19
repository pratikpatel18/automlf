"""The ranked models, their baseline and warnings (`GET /jobs/{id}/leaderboard`)."""

from __future__ import annotations

from typing import Any

import pandas as pd
import streamlit as st


def frame(lb: dict[str, Any]) -> pd.DataFrame:
    """One row per ranked model, then the baseline row (not ranked)."""
    rows: list[dict[str, Any]] = []
    for it in lb["items"]:
        rows.append(
            {
                "rank": str(it["rank"]),
                "algorithm": it["algorithm_key"],
                "cv mean": it["cv_mean"],
                "cv std": it["cv_std"],
                "test": it["test_score"],
                **{k: v for k, v in it["test_metrics"].items() if k != lb["metric"]},
                "fit (s)": it.get("fit_seconds"),
                "ms / 1k rows": it.get("inference_ms_per_1k"),
                "size (KB)": round(it["model_size_bytes"] / 1024, 1)
                if it.get("model_size_bytes")
                else None,
                "trials": it.get("trials_done"),
            }
        )
    base = lb.get("baseline")
    if base:
        rows.append(
            {
                "rank": "",
                "algorithm": "baseline (no model)",
                "test": base["test_score"],
                **{k: v for k, v in base["test_metrics"].items() if k != lb["metric"]},
            }
        )
    return pd.DataFrame(rows)


def render(lb: dict[str, Any]) -> None:
    direction = "higher" if lb["greater_is_better"] else "lower"
    st.caption(
        f"Ranked by cross-validated **{lb['metric']}** ({direction} is better). The test column "
        "is the score on data the models never saw; it was not used to choose the winner."
    )
    st.dataframe(frame(lb), hide_index=True, use_container_width=True)
    for f in lb.get("failed", []):
        st.error(f"{f.get('algorithm_key', 'A model')} failed: {f.get('error', 'unknown error')}")
    for w in lb.get("warnings", []):
        st.warning(w["message"] if isinstance(w, dict) else str(w))
