"""Preprocessor agent (AGENTS.md §6): training-split statistics -> plan -> pipeline factory.

Nothing is fitted here. The factory returns unfitted pipelines; each trainer fits them on training
folds only, which is what keeps preprocessing leakage-free.
"""

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator

from automl_forge.core.context import AuditEntry
from automl_forge.core.planning import PluginLike, ResolvedPlan, plan_audit, resolve_plan
from automl_forge.core.processing.pipeline import build_pipeline
from automl_forge.core.schemas import ColumnOverride, PreprocessingOptions


@dataclass
class PreprocessResult:
    plan: ResolvedPlan
    stats: dict[str, Any]
    audit: list[AuditEntry]
    make_pipeline: Callable[[PluginLike, BaseEstimator], BaseEstimator]


def training_stats(
    X_train: pd.DataFrame, y_train: pd.Series, column_types: dict[str, str], task_type: str
) -> dict[str, Any]:
    """Per-column facts the auto rules need, from the training split only."""
    cols: dict[str, dict[str, Any]] = {}
    for name, kind in column_types.items():
        x = X_train[name]
        info: dict[str, Any] = {"type": kind, "missing_pct": float(x.isna().mean())}
        if kind == "numeric":
            v = x.astype("float64").dropna()
            q1, q3 = (v.quantile(0.25), v.quantile(0.75)) if len(v) else (0.0, 0.0)
            iqr = q3 - q1
            outside = (
                ((v < q1 - 1.5 * iqr) | (v > q3 + 1.5 * iqr)).mean() if len(v) and iqr > 0 else 0.0
            )
            info |= {"skew": float(v.skew()) if len(v) > 2 else 0.0, "outlier_pct": float(outside)}
        else:
            info["n_levels"] = int(x.nunique())
        cols[name] = info
    stats: dict[str, Any] = {
        "n_train": len(X_train),
        "columns": cols,
        "imbalance_ratio": None,
        "minority_count": None,
        "target_min": None,
        "target_has_zero": False,
    }
    if task_type == "regression":
        stats["target_min"] = float(np.min(y_train))
        stats["target_has_zero"] = bool((y_train == 0).any())
    else:
        counts = y_train.value_counts()
        stats["imbalance_ratio"] = float(counts.min() / counts.max())
        stats["minority_count"] = int(counts.min())
    return stats


def preprocess(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    column_types: dict[str, str],
    task_type: str,
    options: PreprocessingOptions,
    overrides: dict[str, ColumnOverride],
    plugins: list[PluginLike],
    *,
    cv_folds: int = 5,
    seed: int = 42,
) -> PreprocessResult:
    """Raises PlanValidationError for V-06…V-11 violations."""
    types = {c: t for c, t in column_types.items() if c in X_train.columns}
    stats = training_stats(X_train, y_train, types, task_type)
    plan = resolve_plan(stats, options, overrides, task_type, plugins, cv_folds=cv_folds)
    minority = int((stats["minority_count"] or 0) * (cv_folds - 1) / cv_folds)

    def make_pipeline(plugin: PluginLike, estimator: BaseEstimator) -> BaseEstimator:
        return build_pipeline(
            plan, plugin.key, estimator, options, seed=seed, minority_in_fold=minority
        )

    return PreprocessResult(plan, stats, plan_audit(plan), make_pipeline)
