"""The ranked models, their baseline and warnings (`GET /jobs/{id}/leaderboard`)."""

from __future__ import annotations

from typing import Any

import pandas as pd
import streamlit as st

from automl_forge.ui.components.markup import table
from automl_forge.ui.format import duration_text, score_text


def frame(lb: dict[str, Any], names: dict[str, str] | None = None) -> pd.DataFrame:
    """One row per ranked model, then the baseline row (not ranked). `names`: key -> label."""
    n = names or {}
    m = n.get(lb["metric"], lb["metric"])
    rows: list[dict[str, Any]] = []
    for it in lb["items"]:
        rows.append(
            {
                "Rank": str(it["rank"]),
                "Model": n.get(it["algorithm_key"], it["algorithm_key"]),
                f"CV {m}": it["cv_mean"],
                "CV std": it["cv_std"],
                f"Test {m}": it["test_score"],
                **{n.get(k, k): v for k, v in it["test_metrics"].items() if k != lb["metric"]},
                "Fit time (s)": it.get("fit_seconds"),
                "Predict ms / 1k rows": it.get("inference_ms_per_1k"),
                "Size (KB)": round(it["model_size_bytes"] / 1024, 1)
                if it.get("model_size_bytes")
                else None,
                "Trials": it.get("trials_done"),
            }
        )
    base = lb.get("baseline")
    if base:
        rows.append(
            {
                "Rank": "",
                "Model": "Baseline (no model)",
                f"Test {m}": base["test_score"],
                **{n.get(k, k): v for k, v in base["test_metrics"].items() if k != lb["metric"]},
            }
        )
    return pd.DataFrame(rows)


SCORE = st.column_config.NumberColumn(format="%.4f")
PLAIN = ("Rank", "Model", "Fit time (s)", "Predict ms / 1k rows", "Size (KB)", "Trials")


def rows(lb: dict[str, Any], names: dict[str, str]) -> list[list[Any]]:
    """The short version: who won, by how much, and what it cost."""
    out = [
        [
            names.get(it["algorithm_key"], it["algorithm_key"]),
            f"{score_text(it['cv_mean'])} \u00b1 {score_text(it['cv_std'])}",
            score_text(it["test_score"]),
            duration_text(it.get("fit_seconds")),
            it.get("trials_done") or "-",
        ]
        for it in lb["items"]
    ]
    if base := lb.get("baseline"):
        out.append(["No model", "not ranked", score_text(base["test_score"]), "-", "-"])
    return out


def render(lb: dict[str, Any], names: dict[str, str] | None = None) -> None:
    n = names or {}
    direction = "higher" if lb["greater_is_better"] else "lower"
    st.markdown(
        f"Ranked by **{n.get(lb['metric'], lb['metric'])}** in cross-validation ({direction} is "
        "better). The test score comes from rows no model has seen. It did not pick the winner."
    )
    kind = "ranked with-baseline" if lb.get("baseline") else "ranked"
    st.html(
        table(["Model", "Cross-validation", "Test", "Final fit", "Tries"], rows(lb, n),
              numbers=(1, 2, 3, 4), kind=kind)
    )  # fmt: skip
    for f in lb.get("failed", []):
        name = n.get(f.get("algorithm_key", ""), f.get("algorithm_key", "A model"))
        st.error(f"{name} failed: {f.get('error', 'unknown error')}")
    for w in lb.get("warnings", []):
        st.warning(w["message"] if isinstance(w, dict) else str(w))
    with st.expander("Every metric, speed and size"):
        df = frame(lb, n)
        st.dataframe(
            df,
            hide_index=True,
            use_container_width=True,
            column_config={
                **{c: SCORE for c in df.columns if c not in PLAIN},
                "Fit time (s)": st.column_config.NumberColumn(format="%.2f"),
                "Predict ms / 1k rows": st.column_config.NumberColumn(format="%.1f"),
            },
        )
