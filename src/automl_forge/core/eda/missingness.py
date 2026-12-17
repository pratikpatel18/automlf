"""EDA part 3: missing values (bar, matrix on sampled rows, co-missing correlation)."""

from typing import Any

import pandas as pd
import plotly.graph_objects as go

from automl_forge.core.agents.profiler import normalize_tokens
from automl_forge.core.eda._plot import to_spec

MATRIX_ROWS = 1000


def missingness(
    df: pd.DataFrame, report: dict[str, Any], seed: int = 0, max_columns: int = 30
) -> dict[str, Any]:
    with_missing = [c for c in report["columns"] if c["n_missing"] > 0]
    with_missing.sort(key=lambda c: -c["n_missing"])
    out: dict[str, Any] = {
        "columns": [
            {"name": c["name"], "n_missing": c["n_missing"], "missing_pct": c["missing_pct"]}
            for c in with_missing
        ]
    }
    if not with_missing:
        return out | {"plots": {}, "co_missing": []}
    names = [c["name"] for c in with_missing][:max_columns]
    bar = go.Figure(
        go.Bar(
            x=[c["missing_pct"] * 100 for c in with_missing][:max_columns], y=names, orientation="h"
        )
    )
    bar.update_yaxes(autorange="reversed")
    flags = df[names].apply(normalize_tokens).isna()
    rows = flags.sample(min(MATRIX_ROWS, len(flags)), random_state=seed).sort_index()
    matrix = go.Figure(go.Heatmap(z=rows.to_numpy().astype(int), x=names, showscale=False,
                                  colorscale=[[0, "#e5e7eb"], [1, "#1f2937"]]))  # fmt: skip
    matrix.update_yaxes(autorange="reversed", title="sampled rows")
    plots = {
        "bar": to_spec(bar, "Missing values per column (%)"),
        "matrix": to_spec(matrix, "Missingness matrix (dark = missing)"),
    }
    varying = flags.loc[:, flags.nunique() > 1]  # a flag that never varies has no correlation
    co: list[dict[str, Any]] = []
    if varying.shape[1] > 1:
        corr = varying.astype(float).corr()
        cols = list(corr.columns)
        co = [
            {"a": a, "b": b, "corr": round(float(corr.loc[a, b]), 4)}
            for i, a in enumerate(cols)
            for b in cols[i + 1 :]
            if abs(corr.loc[a, b]) >= 0.3
        ]
        co.sort(key=lambda r: -abs(r["corr"]))
        heat = go.Figure(
            go.Heatmap(z=corr.to_numpy(), x=cols, y=cols, zmin=-1, zmax=1, colorscale="RdBu_r")
        )
        plots["co_missing"] = to_spec(heat, "Co-missing correlation")
    return out | {"plots": plots, "co_missing": co}
