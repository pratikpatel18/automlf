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
