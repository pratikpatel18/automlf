"""Plotly figures in the dashboard's look. The pipeline stores them as JSON (`{data, layout}`)."""

from __future__ import annotations

from typing import Any

import plotly.graph_objects as go
import streamlit as st

ONE = ["#46566B"]  # a single series stays neutral: blue pen means "a person decided this"
SERIES = ["#2C6FB7", "#C98512", "#B8476A", "#7A5CC0", "#0B8A6A", "#C4571B"]  # colour-blind safe


def styled(fig: go.Figure) -> go.Figure:
    # one label per line for bars and heatmaps that name columns
    lines = [
        len(t.y)
        for t in fig.data
        if (t.type == "heatmap" or (t.type == "bar" and t.orientation == "h"))
        and t.y is not None and len(t.y) and isinstance(t.y[0], str)
    ]  # fmt: skip
    fig.update_layout(
        colorway=ONE if len(fig.data) == 1 else SERIES,
        font={"family": "Source Sans Pro, sans-serif", "size": 13, "color": "#1C2430"},
        title={"x": 0, "xanchor": "left", "font": {"size": 15, "weight": 600}},
        legend={"orientation": "h", "x": 0, "y": 1, "yanchor": "bottom"},
        margin={"l": 50, "r": 16, "t": 72, "b": 48},
        height=max(200, 120 + 24 * max(lines)) if lines else 320,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
    )
    fig.update_xaxes(automargin=True)
    fig.update_yaxes(automargin=True)
    return fig


def show(spec: dict[str, Any] | go.Figure, key: str) -> None:
    st.plotly_chart(
        styled(go.Figure(spec)),
        use_container_width=True,
        theme=None,
        key=key,
        config={"displaylogo": False},
    )


def grid(plots: dict[str, dict[str, Any]], key: str, columns: int = 2) -> None:
    """Every plot of a {name: spec} dict, side by side."""
    cols = st.columns(columns, gap="large")
    for i, (name, spec) in enumerate(plots.items()):
        with cols[i % columns]:
            show(spec, f"{key}:{name}")
