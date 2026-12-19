"""Plotly figures stored by the pipeline as JSON (`{data, layout}`), drawn as they are."""

from __future__ import annotations

from typing import Any

import plotly.graph_objects as go
import streamlit as st


def show(spec: dict[str, Any], key: str) -> None:
    st.plotly_chart(go.Figure(spec), use_container_width=True, key=key)


def grid(plots: dict[str, dict[str, Any]], key: str, columns: int = 2) -> None:
    """Every plot of a {name: spec} dict, side by side."""
    cols = st.columns(columns)
    for i, (name, spec) in enumerate(plots.items()):
        with cols[i % columns]:
            show(spec, f"{key}:{name}")
