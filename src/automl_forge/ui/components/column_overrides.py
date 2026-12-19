"""Menu Card step 5: per-column overrides as an editable table (MENU_CARD.md §7)."""

from __future__ import annotations

from typing import Any

import pandas as pd
import streamlit as st

FIELDS = ("type", "imputation", "encoding", "outliers")


def to_frame(menu: dict[str, Any], target: str | None) -> pd.DataFrame:
    rows = [
        {"column": c["name"], "detected": c["detected_type"], **dict.fromkeys(FIELDS)}
        for c in menu["columns"]
        if c["name"] != target
    ]
    return pd.DataFrame(rows, columns=["column", "detected", *FIELDS])


def to_overrides(frame: pd.DataFrame) -> dict[str, dict[str, str]]:
    """Blank cells mean 'let the app decide'; only filled cells become overrides."""
    out: dict[str, dict[str, str]] = {}
    for row in frame.to_dict("records"):
        picked = {f: row[f] for f in FIELDS if isinstance(row.get(f), str) and row[f]}
        if picked:
            out[row["column"]] = picked
    return out


def render(menu: dict[str, Any], target: str | None, key: str) -> dict[str, dict[str, str]]:
    st.caption(
        "Leave a cell empty to let the app decide (it explains every decision in the plan). "
        "Anything you set here wins over the options in the other steps."
    )
    frame = to_frame(menu, target)
    if frame.empty:
        st.info("Pick a dataset and target first.")
        return {}
    options = menu["column_overrides"]
    edited = st.data_editor(
        frame,
        key=key,
        hide_index=True,
        use_container_width=True,
        disabled=["column", "detected"],
        column_config={
            f: st.column_config.SelectboxColumn(f.capitalize(), options=options[f]) for f in FIELDS
        },
    )
    return to_overrides(edited)
