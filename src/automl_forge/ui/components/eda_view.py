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


# --- the full EDA of a finished job (`eda.json`) ------------------------------------------------
def _table(rows: list[dict[str, Any]]) -> None:
    if rows:
        st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)


def render_full(eda: dict[str, Any], key: str) -> None:
    """Overview, insights, target, per-column plots, associations, missing values, correlations."""
    from automl_forge.ui.components import plots

    o = eda["overview"]
    a, b, c, d = st.columns(4)
    a.metric("Rows", f"{o['n_rows']:,}")
    b.metric("Columns", o["n_cols"])
    c.metric("Duplicate rows", o["duplicate_rows"])
    d.metric("Missing cells", f"{o['missing_pct']:.2%}")
    for ins in eda.get("insights", []):
        st.markdown(f"- {ins['message']}" + (f" _{ins['hint']}_" if ins.get("hint") else ""))
    for w in eda.get("warnings", []):
        st.warning(w["message"])

    st.subheader("Target")
    plots.grid(eda["target"].get("plots", {}), f"{key}:target")

    st.subheader("One column at a time")
    columns = list(eda["univariate"])
    if columns:
        pick = st.selectbox("Column", columns, key=f"{key}:col")
        plots.grid(eda["univariate"][pick], f"{key}:uni:{pick}")
        stats = [s for s in eda["bivariate"]["stats"] if s["column"] == pick]
        if stats:
            s = stats[0]
            st.caption(
                f"Against the target: {s['test']}, p = {s['p_value']:.3g}, "
                f"{s['effect_name']} = {s['effect']:.2f}"
            )
            plots.grid(eda["bivariate"]["plots"].get(pick, {}), f"{key}:bi:{pick}")

    st.subheader("Which columns relate most to the target")
    _table(eda["association"]["ranking"])
    plots.grid(eda["association"].get("plots", {}), f"{key}:assoc")

    st.subheader("Missing values")
    _table(eda["missing"]["columns"])
    plots.grid(eda["missing"].get("plots", {}), f"{key}:missing")

    st.subheader("Correlations")
    plots.grid(eda["correlations"].get("plots", {}), f"{key}:corr")
    _table(eda["correlations"]["high_pairs"])
