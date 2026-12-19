"""Draws a dataset's light profile (Explore tab): overview, column table, one chart per column."""

from __future__ import annotations

from typing import Any

import pandas as pd
import plotly.graph_objects as go
import streamlit as st


def column_table(profile: dict[str, Any]) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "column": c["name"],
                "type": c["inferred_type"],
                "missing %": round(100 * c.get("missing_pct", 0.0), 2),
                "unique": c["n_unique"],
            }
            for c in profile["columns"]
        ]
    )


def column_figure(col: dict[str, Any]) -> go.Figure | None:
    """Histogram for numbers, top levels for categories; None when the profile has no detail."""
    st_ = col.get("stats") or {}
    if "hist_counts" in st_ and "hist_edges" in st_:
        e = st_["hist_edges"]
        centers = [(a + b) / 2 for a, b in zip(e[:-1], e[1:], strict=False)]
        fig = go.Figure(go.Bar(x=centers, y=st_["hist_counts"]))
    elif st_.get("top"):
        labels, counts = zip(*st_["top"], strict=True)
        fig = go.Figure(go.Bar(x=[str(x) for x in labels], y=list(counts)))
    else:
        return None
    fig.update_layout(title=col["name"], margin={"t": 40, "b": 20}, height=300)
    return fig


def render(profile: dict[str, Any], key: str) -> None:
    a, b, c = st.columns(3)
    a.metric("Rows", f"{profile['n_rows']:,}")
    b.metric("Columns", profile["n_cols"])
    if profile.get("sampled_rows") and profile["sampled_rows"] < profile["n_rows"]:
        c.metric("Profiled on a sample of", f"{profile['sampled_rows']:,}")
    st.dataframe(column_table(profile), hide_index=True, use_container_width=True)
    names = [col["name"] for col in profile["columns"]]
    pick = st.selectbox("Look at a column", names, key=f"{key}:col")
    col = next(c for c in profile["columns"] if c["name"] == pick)
    fig = column_figure(col)
    if fig:
        st.plotly_chart(fig, use_container_width=True, key=f"{key}:fig")
    else:
        st.caption("No chart for this column type.")
