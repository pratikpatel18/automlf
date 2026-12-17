"""Shared in-memory preparation for the target-aware EDA parts (never touches the input frame)."""

from typing import Any

import pandas as pd

from automl_forge.core.agents.profiler import normalize_tokens, target_labels, typed_series

FEATURE_KINDS = ("numeric", "categorical", "boolean")
MAX_LEVELS = 50  # categorical features with more levels get no chi-square / Cramér's V


def prepare(
    df: pd.DataFrame, report: dict[str, Any], target: str, info: dict[str, Any]
) -> tuple[pd.DataFrame, pd.Series, dict[str, str]]:
    """(features, y, kinds) on rows that have a target; numeric text parsed, tokens as NaN."""
    y = target_labels(df[target])
    keep = y.notna()
    kinds = {
        c["name"]: c["inferred_type"]
        for c in report["columns"]
        if c["name"] != target and c["inferred_type"] in FEATURE_KINDS
    }
    cols = {}
    for name, kind in kinds.items():
        s = normalize_tokens(df[name])[keep]
        cols[name] = (
            typed_series(s, kind) if kind == "numeric" else s.astype("object").where(s.notna())
        )
    y = y[keep]
    y = y.astype("float64") if info["task_type"] == "regression" else y.astype(str)
    return pd.DataFrame(cols), y, kinds


def rank_columns(report: dict[str, Any], order: list[str] | None) -> dict[str, Any]:
    """Copy of the report whose columns follow `order` (best first); the rest keep file order."""
    if not order:
        return report
    pos = {n: i for i, n in enumerate(order)}
    cols = sorted(report["columns"], key=lambda c: pos.get(c["name"], len(pos)))
    return {**report, "columns": cols}
