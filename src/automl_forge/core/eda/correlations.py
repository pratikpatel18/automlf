"""EDA part 7: Pearson + Spearman (numeric), Cramér's V (categorical), and the |r| > 0.9 pairs."""

from typing import Any

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from scipy.stats import chi2_contingency

from automl_forge.core.agents.profiler import typed_series
from automl_forge.core.eda._plot import to_spec

HIGH = 0.9
MAX_LEVELS = 50  # Cramér's V is skipped for columns with more levels (sparse tables)


def cramers_v(a: pd.Series, b: pd.Series) -> float:
    """Bias-corrected Cramér's V (Bergsma 2013)."""
    table = pd.crosstab(a, b)
    if table.shape[0] < 2 or table.shape[1] < 2:
        return 0.0
    n = table.to_numpy().sum()
    chi2 = chi2_contingency(table, correction=False)[0]
    r, k = table.shape
    phi2 = max(0.0, chi2 / n - (k - 1) * (r - 1) / (n - 1))
    rc, kc = r - (r - 1) ** 2 / (n - 1), k - (k - 1) ** 2 / (n - 1)
    denom = min(kc - 1, rc - 1)
    return float(np.sqrt(phi2 / denom)) if denom > 0 else 0.0


def _heat(m: pd.DataFrame, title: str, lo: float) -> dict[str, Any]:
    scale = "RdBu_r" if lo < 0 else "Blues"
    z = m.round(3).to_numpy()
    fig = go.Figure(
        go.Heatmap(z=z, x=list(m.columns), y=list(m.index), zmin=lo, zmax=1, colorscale=scale)
    )
    fig.update_yaxes(autorange="reversed")
    return to_spec(fig, title)


def _pairs(m: pd.DataFrame, method: str) -> list[dict[str, Any]]:
    cols = list(m.columns)
    found = [
        {"a": a, "b": b, "method": method, "value": round(float(m.loc[a, b]), 4)}
        for i, a in enumerate(cols)
        for b in cols[i + 1 :]
        if abs(m.loc[a, b]) > HIGH
    ]
    return sorted(found, key=lambda r: -abs(r["value"]))


def correlations(df: pd.DataFrame, report: dict[str, Any], max_columns: int = 30) -> dict[str, Any]:
    """Heatmaps and the high-pair list use at most `max_columns` columns per kind."""
    kinds = {c["name"]: c["inferred_type"] for c in report["columns"]}
    num = [n for n, k in kinds.items() if k == "numeric"][:max_columns]
    is_cat = ("categorical", "boolean")
    cat = [
        c["name"]
        for c in report["columns"]
        if c["inferred_type"] in is_cat and c["n_unique"] <= MAX_LEVELS
    ][:max_columns]
    out: dict[str, Any] = {"plots": {}, "high_pairs": []}
    if len(num) > 1:
        x = pd.DataFrame({n: typed_series(df[n], "numeric") for n in num})
        for method in ("pearson", "spearman"):
            m = x.corr(method=method).fillna(0.0)
            out["plots"][method] = _heat(m, f"{method.title()} correlation", -1)
            out["high_pairs"] += _pairs(m, method)
    if len(cat) > 1:
        v = pd.DataFrame(1.0, index=cat, columns=cat)
        for i, a in enumerate(cat):
            for b in cat[i + 1 :]:
                v.loc[a, b] = v.loc[b, a] = cramers_v(df[a], df[b])
        out["plots"]["cramers_v"] = _heat(v, "Cramér's V", 0)
        out["high_pairs"] += _pairs(v, "cramers_v")
    return out
