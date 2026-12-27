"""Draws a dataset's light profile (Explore tab) and the full EDA of a finished job."""

from __future__ import annotations

from typing import Any

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from automl_forge.ui.components import plots
from automl_forge.ui.components.markup import KIND

EFFECT = {"cramers_v": "Cram\u00e9r's V", "eta2": "eta squared", "spearman_rho": "Spearman \u03c1"}


def table(rows: Any) -> None:
    st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)


def column_table(profile: dict[str, Any]) -> list[dict[str, Any]]:
    return [
        {
            "Column": c["name"],
            "Type": KIND.get(c["inferred_type"], c["inferred_type"]),
            "Missing %": round(100 * c.get("missing_pct", 0.0), 2),
            "Unique values": c["n_unique"],
        }
        for c in profile["columns"]
    ]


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
    fig.update_layout(title=col["name"], yaxis_title="rows", template="plotly_white")
    return fig


def render(profile: dict[str, Any], key: str) -> None:
    if profile.get("sampled_rows") and profile["sampled_rows"] < profile["n_rows"]:
        st.caption(f"Measured on a sample of {profile['sampled_rows']:,} rows.")
    left, right = st.columns(2, gap="large")
    with left:
        table(column_table(profile))
    figures = {col["name"]: column_figure(col) for col in profile["columns"]}
    names = list(figures)
    first = next((i for i, n in enumerate(names) if figures[n]), 0)  # an ID column has no chart
    with right:
        pick = st.selectbox("Look at a column", names, index=first, key=f"{key}:col")
        if fig := figures[pick]:
            plots.show(fig, f"{key}:fig")
        else:
            st.caption("There is no chart for this kind of column.")


# --- the full EDA of a finished job (`eda.json`) ------------------------------------------------
def link_text(s: dict[str, Any]) -> str:
    """The test between one column and the target, in words."""
    p = "p < 0.001" if s["p_value"] < 0.001 else f"p = {s['p_value']:.3f}"
    name = EFFECT.get(s["effect_name"], s["effect_name"].replace("_", " "))
    return f"Link with the target: {name} {s['effect']:.2f} ({s['test']} test, {p})."


def render_full(eda: dict[str, Any], key: str) -> None:
    """Overview, insights, target, per-column plots, associations, missing values, correlations."""
    o = eda["overview"]
    a, b, c, d = st.columns(4)
    a.metric("Rows", f"{o['n_rows']:,}")
    b.metric("Columns", o["n_cols"])
    c.metric("Duplicate rows", f"{o['duplicate_rows']:,}")
    d.metric("Missing cells", f"{o['missing_pct']:.2%}")

    if eda.get("insights"):
        st.header("What stands out")
        st.markdown(
            "\n".join(
                f"- {ins['message']}" + (f" _{ins['hint']}_" if ins.get("hint") else "")
                for ins in eda["insights"]
            )
        )
    for w in eda.get("warnings", []):
        st.warning(w["message"])

    target, related = st.columns(2, gap="large")
    with target:
        st.header("Target")
        for name, spec in eda["target"].get("plots", {}).items():
            plots.show(spec, f"{key}:target:{name}")
    with related:
        st.header("Which columns relate most to it")
        for name, spec in eda["association"].get("plots", {}).items():
            plots.show(spec, f"{key}:assoc:{name}")
        if eda["association"]["ranking"]:
            with st.expander("See the numbers"):
                table(
                    pd.DataFrame(eda["association"]["ranking"]).rename(
                        columns={"column": "Column", "mutual_info": "Mutual information"}
                    )
                )

    st.header("One column at a time")
    columns = list(eda["univariate"])
    if columns:
        pick = st.selectbox("Column", columns, key=f"{key}:col")
        stats = [s for s in eda["bivariate"]["stats"] if s["column"] == pick]
        if stats:
            st.caption(link_text(stats[0]))
        both = {
            **{f"uni:{n}": p for n, p in eda["univariate"][pick].items()},
            **{f"bi:{n}": p for n, p in eda["bivariate"]["plots"].get(pick, {}).items()},
        }
        plots.grid(both, f"{key}:{pick}")

    st.header("Missing values")
    if eda["missing"]["columns"]:
        table(
            {
                "Column": m["name"],
                "Missing rows": m["n_missing"],
                "Missing %": round(100 * m["missing_pct"], 2),
            }
            for m in eda["missing"]["columns"]
        )
        plots.grid(eda["missing"].get("plots", {}), f"{key}:missing")
    else:
        st.markdown("Every cell has a value.")

    st.header("Correlations")
    plots.grid(eda["correlations"].get("plots", {}), f"{key}:corr")
    if eda["correlations"]["high_pairs"]:
        st.caption("Pairs that say almost the same thing:")
        table(
            {
                "Column": h["a"],
                "And": h["b"],
                "Measure": EFFECT.get(h["method"], h["method"].capitalize()),
                "Value": round(h["value"], 3),
            }
            for h in eda["correlations"]["high_pairs"]
        )
