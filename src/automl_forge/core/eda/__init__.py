"""EDA (AGENTS.md §3, parts 1-8).

Everything works on in-memory copies; the input frame is never modified. Descriptive only
(ADR-021): the target is used on the full data here, and no automatic decision is based on it.
"""

from typing import Any

import pandas as pd

from automl_forge.core.agents.profiler import (
    column_warnings,
    leakage_warnings,
    normalize_tokens,
    suggest_task,
)
from automl_forge.core.eda._data import prepare, rank_columns
from automl_forge.core.eda.association import association
from automl_forge.core.eda.bivariate import bivariate
from automl_forge.core.eda.correlations import correlations
from automl_forge.core.eda.insights import insights
from automl_forge.core.eda.missingness import missingness
from automl_forge.core.eda.overview import overview
from automl_forge.core.eda.target import target_section
from automl_forge.core.eda.univariate import univariate


def run_eda(
    df: pd.DataFrame,
    report: dict[str, Any],
    *,
    target: str | None = None,
    task_type: str | None = None,
    bivariate_on: bool = True,
    max_columns: int = 30,
    plot_sample_rows: int = 5000,
    high_missing: float = 0.6,
    seed: int = 0,
) -> dict[str, Any]:
    """`report` is the output of `agents.profiler.profile(df)`.

    With a `target`, adds the target section, warnings, and (if `bivariate_on`) feature-vs-target
    statistics, mutual-information ranking and key insights. `max_columns` limits detailed plots;
    statistics always cover every column.
    """
    out: dict[str, Any] = {"overview": overview(report)}
    info: dict[str, Any] | None = None
    warnings = column_warnings(report, target, high_missing)
    order: list[str] | None = None
    X = y = flags = None
    bi: dict[str, Any] = {"stats": []}
    if target is not None:
        info = suggest_task(df[target], task_type)
        X, y, kinds = prepare(df, report, target, info)
        out["task"] = {k: v for k, v in info.items() if k != "warnings"}
        out["target"] = target_section(y, info)
        warnings += info["warnings"] + leakage_warnings(df, report, target, info)
        if bivariate_on:
            assoc = association(X, y, info, kinds, seed)
            order = [r["column"] for r in assoc["ranking"]]
            bi = bivariate(X, y, info, kinds, order=order, max_columns=max_columns,
                           plot_sample_rows=plot_sample_rows, seed=seed)  # fmt: skip
            out["bivariate"], out["association"] = bi, assoc
            miss = [
                c["name"] for c in report["columns"] if c["n_missing"] > 0 and c["name"] != target
            ]
            if miss:
                keep = X.index
                flags = df.loc[keep, miss].apply(normalize_tokens).isna()
    ranked = rank_columns(report, order)
    out["univariate"] = univariate(df, ranked, plot_sample_rows, seed, max_columns)
    out["missing"] = missingness(df, ranked, seed, max_columns)
    out["correlations"] = correlations(df, ranked, max_columns)
    out["warnings"] = warnings
    out["insights"] = insights(
        report, target, info, bi["stats"], out["correlations"]["high_pairs"], flags, y
    )
    return out
