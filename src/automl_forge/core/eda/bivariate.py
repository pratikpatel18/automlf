"""EDA part 5: each feature against the target (statistics on all rows, plots on a sample)."""

from typing import Any

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from scipy.stats import chi2_contingency, kruskal, spearmanr

from automl_forge.core.eda._data import MAX_LEVELS
from automl_forge.core.eda._plot import to_spec
from automl_forge.core.eda.correlations import cramers_v

SHOWN_LEVELS = 10


def eta_squared(x: pd.Series, groups: pd.Series) -> float:
    """Share of the variance of `x` explained by the group (0..1)."""
    ok = x.notna()
    x, groups = x[ok], groups[ok]
    sst = float(((x - x.mean()) ** 2).sum())
    if sst == 0:
        return 0.0
    g = x.groupby(groups).agg(["count", "mean"])
    return float((g["count"] * (g["mean"] - x.mean()) ** 2).sum() / sst)


def _kruskal_p(x: pd.Series, groups: pd.Series) -> float:
    parts = [v.dropna().to_numpy() for _, v in x.groupby(groups) if v.notna().any()]
    if len(parts) < 2:
        return 1.0
    try:
        return float(kruskal(*parts).pvalue)
    except ValueError:  # every value identical
        return 1.0


def _stat_row(name: str, kind: str, task: str, x: pd.Series, y: pd.Series) -> dict[str, Any] | None:
    row: dict[str, Any] = {"column": name, "kind": kind}
    if kind == "numeric":
        if x.notna().sum() < 3:
            return None
        if task == "regression":
            ok = x.notna()
            rho, p = spearmanr(x[ok], y[ok])
            if np.isnan(rho):  # a constant column has no rank correlation
                rho, p = 0.0, 1.0
            return row | {"test": "spearman", "p_value": float(p),
                          "effect_name": "spearman_rho", "effect": float(rho)}  # fmt: skip
        return row | {"test": "kruskal", "p_value": _kruskal_p(x, y),
                      "effect_name": "eta2", "effect": eta_squared(x, y)}  # fmt: skip
    if x.nunique() > MAX_LEVELS or x.nunique() < 2:
        return None
    if task == "regression":
        return row | {"test": "kruskal", "p_value": _kruskal_p(y, x),
                      "effect_name": "eta2", "effect": eta_squared(y, x)}  # fmt: skip
    table = pd.crosstab(x, y)
    p = float(chi2_contingency(table, correction=False)[1]) if min(table.shape) > 1 else 1.0
    return row | {
        "test": "chi2",
        "p_value": p,
        "effect_name": "cramers_v",
        "effect": cramers_v(x, y),
    }


def _plot(
    name: str, kind: str, task: str, x: pd.Series, y: pd.Series, sample: pd.Index, seed: int
) -> dict[str, Any]:
    x, y = x.loc[sample], y.loc[sample]
    if task == "regression":
        if kind == "numeric":
            ok = x.notna()
            fig = go.Figure(
                go.Scattergl(x=x[ok], y=y[ok], mode="markers", marker={"opacity": 0.4}, name="rows")
            )
            if ok.sum() > 2 and x[ok].nunique() > 1:
                a, b = np.polyfit(x[ok], y[ok], 1)
                xs = np.array([x[ok].min(), x[ok].max()])
                fig.add_scatter(x=xs, y=a * xs + b, mode="lines", name="trend")
            return {"scatter": to_spec(fig, f"{name} vs target")}
        levels = x.value_counts().index[:SHOWN_LEVELS]
        fig = go.Figure([go.Box(y=y[x == lv], name=str(lv)) for lv in levels])
        return {"box": to_spec(fig, f"Target by {name}")}
    if kind == "numeric":
        classes = y.value_counts().index[:SHOWN_LEVELS]
        fig = go.Figure([go.Box(y=x[y == c], name=str(c)) for c in classes])
        return {"box": to_spec(fig, f"{name} by class")}
    levels = x.value_counts().index[:SHOWN_LEVELS]
    share = pd.crosstab(x[x.isin(levels)], y[x.isin(levels)], normalize="index")
    fig = go.Figure(
        [go.Bar(x=[str(i) for i in share.index], y=share[c], name=str(c)) for c in share.columns]
    )
    fig.update_layout(barmode="stack")
    return {"rate": to_spec(fig, f"Target share by {name}")}


def bivariate(
    X: pd.DataFrame, y: pd.Series, info: dict[str, Any], kinds: dict[str, str], *,
    order: list[str], max_columns: int = 30, plot_sample_rows: int = 5000, seed: int = 0,
) -> dict[str, Any]:  # fmt: skip
    """Statistics for every feature; plots only for the first `max_columns` of `order`."""
    task = info["task_type"]
    rows = [r for n in X.columns if (r := _stat_row(n, kinds[n], task, X[n], y)) is not None]
    sample = (
        X.index
        if len(X) <= plot_sample_rows
        else X.sample(plot_sample_rows, random_state=seed).index
    )
    have = {r["column"] for r in rows}
    plots = {n: _plot(n, kinds[n], task, X[n], y, sample, seed) for n in order if n in have}
    plots = dict(list(plots.items())[:max_columns])
    return {"stats": sorted(rows, key=lambda r: -abs(r["effect"])), "plots": plots}
