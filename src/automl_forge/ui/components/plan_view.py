"""The plan preview (`POST /jobs/plan`): what will happen to each column and why, before Run."""

from __future__ import annotations

from typing import Any

import pandas as pd
import streamlit as st


def warning_text(w: dict[str, Any]) -> str:
    """Rule codes like W-03 are worth showing; internal ones like `id_like` are not."""
    code = str(w.get("code", ""))
    return f"{code}: {w['message']}" if code.startswith("W-") else str(w["message"])


def render_errors(errors: list[dict[str, Any]]) -> None:
    for e in errors:
        st.error(f"{e.get('rule') or e.get('field') or 'Error'}: {e.get('message')}")


def column_rows(plan: dict[str, Any]) -> list[dict[str, str]]:
    return [
        {
            "column": c["name"],
            "final type": c["final_type"],
            "what happens": "\n".join(
                f"{s['action']} ({s['decided_by']}): {s['reason']}" for s in c["steps"]
            ),
        }
        for c in plan["columns"]
    ]


def render(plan: dict[str, Any]) -> None:
    st.markdown(f"**Task:** {plan['task_type']}")
    for w in plan.get("warnings", []):
        st.warning(warning_text(w))
    st.subheader("Columns")
    st.dataframe(pd.DataFrame(column_rows(plan)), hide_index=True, use_container_width=True)
    st.subheader("Models")
    for algo, steps in plan["pipelines"].items():
        st.markdown(f"- **{algo}**: {' -> '.join(steps)}")


# --- the plan a finished job really used (`resolved_plan.json`) -----------------------------------
def decision_text(d: Any) -> str:
    """{value, by, reason} -> "median (auto): skewed"; anything else as it is."""
    if isinstance(d, dict) and "value" in d:
        return f"{d['value']} ({d.get('by', '?')}): {d.get('reason', '')}"
    return "-" if d in (None, "") else str(d)


def resolved_rows(plan: dict[str, Any]) -> list[dict[str, Any]]:
    keys = ("imputation", "indicator", "skew", "encoding")
    return [
        {
            "column": name,
            "type": c["type"],
            "missing %": round(100 * c["missing_pct"], 2),
            **{k: decision_text(c.get(k)) for k in keys},
        }
        for name, c in plan["columns"].items()
    ]


def pipeline_rows(pipeline: dict[str, Any]) -> list[dict[str, str]]:
    """One row per step; a per-column step (outliers) gets one row per column."""
    rows = []
    for step, d in pipeline.items():
        if step == "algorithm":
            continue
        if isinstance(d, dict) and d and "value" not in d:
            rows += [
                {"step": f"{step}: {col}", "decision": decision_text(x)} for col, x in d.items()
            ]
        else:
            rows.append({"step": step, "decision": decision_text(d)})
    return rows


def render_resolved(plan: dict[str, Any]) -> None:
    st.markdown(f"**Task:** {plan['task_type']}")
    for w in plan.get("warnings", []):
        st.warning(warning_text(w) if isinstance(w, dict) else str(w))
    st.subheader("Columns")
    st.dataframe(pd.DataFrame(resolved_rows(plan)), hide_index=True, use_container_width=True)
    st.subheader("Pipelines")
    for algo, pipe in plan["pipelines"].items():
        with st.expander(algo):
            st.dataframe(
                pd.DataFrame(pipeline_rows(pipe)), hide_index=True, use_container_width=True
            )
