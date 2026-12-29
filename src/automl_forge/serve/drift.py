"""Data drift between the training sample and what the deployed model was asked (Evidently)."""

from typing import Any

import pandas as pd
from evidently import ColumnMapping
from evidently.metric_preset import DataDriftPreset
from evidently.report import Report

from automl_forge.core.transformers.category_text import category_text

MIN_CURRENT_ROWS = 10


def split_columns(schema: dict[str, Any]) -> tuple[list[str], list[str]]:
    """(numeric, categorical) raw feature names. Dates are left out: drift on a timestamp only
    says time has passed."""
    text_numbers = set(schema["cleaning"]["numeric_text_columns"])
    numeric, categorical = [], []
    for col in schema["raw_columns"]:
        if col["type"] == "datetime":
            continue
        if col["type"] == "numeric" or col["name"] in text_numbers:
            numeric.append(col["name"])
        else:
            categorical.append(col["name"])
    return numeric, categorical


def make_report(
    reference: pd.DataFrame, current: pd.DataFrame, schema: dict[str, Any]
) -> tuple[dict[str, Any], str]:
    numeric, categorical = split_columns(schema)
    numeric = [c for c in numeric if c in reference and c in current]
    categorical = [c for c in categorical if c in reference and c in current]
    ref, cur = (
        reference[numeric + categorical].copy(),
        current.reindex(columns=numeric + categorical),
    )
    for df in (ref, cur):
        for c in numeric:
            df[c] = pd.to_numeric(df[c], errors="coerce")
        if categorical:
            df[categorical] = category_text(df[categorical])
    report = Report(metrics=[DataDriftPreset()])
    report.run(
        reference_data=ref,
        current_data=cur,
        column_mapping=ColumnMapping(numerical_features=numeric, categorical_features=categorical),
    )
    res = next(
        m["result"] for m in report.as_dict()["metrics"] if "drift_by_columns" in m["result"]
    )  # the DataDriftTable metric
    columns = {
        name: {
            "drifted": bool(c["drift_detected"]),
            "test": c["stattest_name"],
            "score": round(float(c["drift_score"]), 4),
        }
        for name, c in res["drift_by_columns"].items()
    }
    summary = {
        "n_reference": len(ref),
        "n_current": len(cur),
        "dataset_drift": bool(res["dataset_drift"]),
        "share_drifted": round(float(res["share_of_drifted_columns"]), 4),
        "drifted_columns": sorted(n for n, c in columns.items() if c["drifted"]),
        "columns": columns,
    }
    return summary, str(report.get_html())
