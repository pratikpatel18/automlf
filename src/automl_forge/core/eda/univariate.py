"""EDA part 2: per-column plots. Numbers come from the profile; this adds the charts."""

from typing import Any

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from scipy.stats import gaussian_kde

from automl_forge.core.agents.profiler import typed_series
from automl_forge.core.eda._plot import to_spec


def _numeric(x: pd.Series, name: str, stats: dict[str, Any]) -> dict[str, Any]:
    x = x.dropna()
    edges = stats["hist_edges"]
    width = (edges[-1] - edges[0]) / len(stats["hist_counts"]) or 1.0
    hist = go.Figure(go.Bar(x=[(a + b) / 2 for a, b in zip(edges, edges[1:], strict=False)],
                            y=stats["hist_counts"], width=width, name="count"))  # fmt: skip
    if len(x) > 2 and x.nunique() > 1:  # KDE scaled to counts so both share one axis
        grid = np.linspace(edges[0], edges[-1], 100)
        hist.add_scatter(x=grid, y=gaussian_kde(x)(grid) * len(x) * width, mode="lines", name="KDE")
    box = go.Figure(go.Box(x=x, name=name, boxpoints="outliers"))
    return {
        "histogram": to_spec(hist, f"{name}: distribution"),
        "box": to_spec(box, f"{name}: box plot"),
    }


def _categorical(stats: dict[str, Any], name: str) -> dict[str, Any]:
    top = stats["top"]
    fig = go.Figure(go.Bar(x=[v for _, v in top], y=[k for k, _ in top], orientation="h"))
    fig.update_yaxes(autorange="reversed")
    return {"bar": to_spec(fig, f"{name}: top {len(top)} values")}


def _datetime(stats: dict[str, Any], name: str) -> dict[str, Any]:
    fig = go.Figure(go.Bar(x=[p for p, _ in stats["counts"]], y=[c for _, c in stats["counts"]]))
    return {"counts": to_spec(fig, f"{name}: rows per {stats['period']}")}


def univariate(
    df: pd.DataFrame,
    report: dict[str, Any],
    plot_sample_rows: int = 5000,
    seed: int = 0,
    max_columns: int = 30,
) -> dict[str, Any]:
    """Charts for at most `max_columns` columns (Phase 6 ranks them by association with the target).

    shortcut: the first N columns in file order are plotted; upgrade when Phase 6 adds the ranking.
    """
    sample = df if len(df) <= plot_sample_rows else df.sample(plot_sample_rows, random_state=seed)
    out: dict[str, Any] = {}
    for col in report["columns"][:max_columns]:
        name, kind, stats = col["name"], col["inferred_type"], col.get("stats")
        if not stats:
            continue
        if kind == "numeric":
            out[name] = _numeric(typed_series(sample[name], kind), name, stats)
        elif kind in ("categorical", "boolean"):
            out[name] = _categorical(stats, name)
        elif kind == "datetime":
            out[name] = _datetime(stats, name)
    return out
