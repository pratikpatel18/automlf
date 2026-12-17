"""EDA part 6: mutual information of each feature with the target (ranks columns for plots)."""

from typing import Any

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from sklearn.feature_selection import mutual_info_classif, mutual_info_regression

from automl_forge.core.eda._plot import to_spec

MI_SAMPLE_ROWS = 10_000
TOP = 20
MI_LEVELS = 20  # levels kept per categorical feature before computing MI


def association(
    X: pd.DataFrame, y: pd.Series, info: dict[str, Any], kinds: dict[str, str], seed: int = 0
) -> dict[str, Any]:
    if X.shape[1] == 0 or len(y) < 10:
        return {"ranking": [], "plots": {}}
    idx = X.index if len(X) <= MI_SAMPLE_ROWS else X.sample(MI_SAMPLE_ROWS, random_state=seed).index
    Xs, ys = X.loc[idx], y.loc[idx]
    cols, discrete = {}, []
    for name in Xs.columns:
        if kinds[name] == "numeric":
            cols[name] = (
                Xs[name].fillna(Xs[name].median() if Xs[name].notna().any() else 0.0).to_numpy()
            )
            discrete.append(False)
        else:  # missing counts as its own level
            # keep the commonest levels, pool the rest: MI is biased upward for near-unique columns
            top = Xs[name].value_counts().index[:MI_LEVELS]
            pooled = Xs[name].where(Xs[name].isin(top) | Xs[name].isna(), "__other__")
            cols[name] = pd.factorize(pooled, use_na_sentinel=False)[0]
            discrete.append(True)
    M = np.column_stack(list(cols.values())).astype("float64")
    if info["task_type"] == "regression":
        mi = mutual_info_regression(M, ys.to_numpy(), discrete_features=discrete, random_state=seed)
    else:
        mi = mutual_info_classif(
            M, pd.factorize(ys)[0], discrete_features=discrete, random_state=seed
        )
    ranking = sorted(
        ({"column": n, "mi": round(float(v), 6)} for n, v in zip(cols, mi, strict=True)),
        key=lambda r: -r["mi"],
    )
    top = ranking[:TOP]
    fig = go.Figure(go.Bar(x=[r["mi"] for r in top], y=[r["column"] for r in top], orientation="h"))
    fig.update_yaxes(autorange="reversed")
    return {
        "ranking": ranking,
        "plots": {"mi": to_spec(fig, f"Mutual information with the target (top {len(top)})")},
    }
