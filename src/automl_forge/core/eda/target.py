"""EDA part 4: the target. Classification: class counts + imbalance. Regression: distribution."""

from typing import Any

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from automl_forge.core.eda._plot import to_spec


def target_section(y: pd.Series, info: dict[str, Any]) -> dict[str, Any]:
    plots: dict[str, Any] = {}
    out: dict[str, Any] = {"task_type": info["task_type"], "n_rows": len(y)}
    if info["task_type"] == "regression":
        out |= {
            "skew": float(y.skew()),
            "min": float(y.min()),
            "max": float(y.max()),
            "mean": float(y.mean()),
        }
        plots["histogram"] = to_spec(go.Figure(go.Histogram(x=y, nbinsx=40)), "Target distribution")
        if y.min() >= 0:  # log view only makes sense for non-negative targets
            plots["log_histogram"] = to_spec(
                go.Figure(go.Histogram(x=np.log1p(y), nbinsx=40)), "Target distribution (log1p)"
            )
    else:
        counts = y.value_counts()
        out |= {
            "class_counts": {str(k): int(v) for k, v in counts.items()},
            "imbalance_ratio": info["imbalance_ratio"],
        }
        plots["class_counts"] = to_spec(
            go.Figure(go.Bar(x=[str(k) for k in counts.index], y=counts.to_numpy())), "Class counts"
        )
    return out | {"plots": plots}
