"""Menu Card step 5: per-column overrides as an editable table (MENU_CARD.md §7)."""

from __future__ import annotations

from typing import Any

import pandas as pd
import streamlit as st

from automl_forge.ui.components.markup import KIND
from automl_forge.ui.components.menu_card import fields_of

AUTO = "Auto"
FIELDS = {  # override field -> column title
    "type": "Read as",
    "imputation": "Fill blanks with",
    "encoding": "Turn into numbers",
    "outliers": "Outliers",
}


def words(menu: dict[str, Any]) -> dict[str, dict[str, str]]:
    """{field: {API value: the label the other steps use for it}}"""
    labels = {**KIND, "exclude": "Leave it out"}
    out = {"type": {v: labels.get(v, v) for v in menu["column_overrides"]["type"]}}
    for field in ("imputation", "encoding", "outliers"):
        labels = {
            c["value"]: c["label"]
            for f in fields_of(menu, "preprocessing")
            if f["key"].endswith(field)  # numeric_imputation and categorical_imputation
            for c in f["choices"]
        }
        out[field] = {v: labels.get(v, v) for v in menu["column_overrides"][field]}
    return out


def to_frame(menu: dict[str, Any], target: str | None) -> pd.DataFrame:
    rows = [
        {
            "column": c["name"],
            "detected": KIND.get(c["detected_type"], c["detected_type"]),
            **dict.fromkeys(FIELDS, AUTO),
        }
        for c in menu["columns"]
        if c["name"] != target
    ]
    return pd.DataFrame(rows, columns=["column", "detected", *FIELDS])


def to_overrides(
    frame: pd.DataFrame, labels: dict[str, dict[str, str]]
) -> dict[str, dict[str, str]]:
    """Auto and blank cells mean 'let the app decide'; the others become overrides."""
    value = {f: {label: v for v, label in labels[f].items()} for f in FIELDS}
    out: dict[str, dict[str, str]] = {}
    for row in frame.to_dict("records"):
        picked = {f: value[f][row[f]] for f in FIELDS if row.get(f) in value[f]}
        if picked:
            out[row["column"]] = picked
    return out


def render(menu: dict[str, Any], target: str | None, key: str) -> dict[str, dict[str, str]]:
    labels, frame = words(menu), to_frame(menu, target)
    edited = st.data_editor(
        frame,
        key=key,
        height=min(38 + 35 * len(frame), 738),  # up to 20 rows without a second scroll bar
        hide_index=True,
        use_container_width=True,
        disabled=["column", "detected"],
        column_config={
            "column": "Column",
            "detected": "Detected",
            **{
                f: st.column_config.SelectboxColumn(
                    title, options=[AUTO, *labels[f].values()], required=True
                )
                for f, title in FIELDS.items()
            },
        },
    )
    return to_overrides(edited, labels)
