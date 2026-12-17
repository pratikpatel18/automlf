"""Plotly figure -> JSON-safe dict (the UI renders it; the HTML report embeds it)."""

import json
from typing import Any

import plotly.graph_objects as go


def to_spec(fig: go.Figure, title: str) -> dict[str, Any]:
    fig.update_layout(
        title=title, template="plotly_white", margin={"l": 50, "r": 20, "t": 50, "b": 50}
    )
    spec: dict[str, Any] = json.loads(fig.to_json())
    return spec
