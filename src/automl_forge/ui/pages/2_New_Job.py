"""New Job: the Menu Card wizard (MENU_CARD.md §1). Nine steps, rendered from `/options/menu`."""

import json
from typing import Any

import pandas as pd
import streamlit as st

from automl_forge.ui.api_client import ApiError
from automl_forge.ui.components import column_overrides, plan_view
from automl_forge.ui.components.menu_card import (
    build_payload,
    effective_defaults,
    fields_of,
    flatten,
    preset_config,
    render_field,
    render_section,
)
from automl_forge.ui.session import go, guard, require_login, show_error

STEPS = [
    "1 Dataset & target",
    "2 Preset",
    "3 Cleaning",
    "4 Preprocessing",
    "5 Column overrides",
    "6 Algorithms",
    "7 Tuning & evaluation",
    "8 EDA, explainability & output",
    "9 Review & run",
]

st.set_page_config(page_title="New Job - AutoML Forge", layout="wide")
c = require_login()
st.title("New Job")
ss = st.session_state
ss.setdefault("nj_epoch", 0)
ss.setdefault("nj_menu", {})
ss.setdefault("nj_loaded", {})
tabs = st.tabs(STEPS)


def load_saved(preset_id: str) -> None:
    """Button callback: runs before the page, so it may set widget state."""
    try:
        cfg = c.get_preset(preset_id)["config"]
    except ApiError as exc:
        ss["nj_error"] = exc
        return
    ss["nj_loaded"] = {k: v for k, v in flatten(cfg).items() if k != "preset"}
    ss["nj_preset"] = cfg.get("preset", "balanced")
    ss["nj_epoch"] += 1


# --- 1 Dataset & target ---------------------------------------------------------------------------
with tabs[0]:
    datasets = [d for d in guard(c.list_datasets) if d["status"] == "ready"]
    if not datasets:
        st.info("Upload a dataset on the Datasets page first.")
        st.stop()
    ids = [d["id"] for d in datasets]
    names = {d["id"]: d["name"] for d in datasets}
    start = ss.get("dataset_id")
    ds_id = st.selectbox(
        "Dataset",
        ids,
        index=ids.index(start) if start in ids else 0,
        format_func=names.get,
        key="nj_dataset",
    )
    ss["dataset_id"] = ds_id
    detail = guard(c.get_dataset, ds_id)
    target = st.selectbox(
        "What do you want to predict?",
        [col["name"] for col in detail["schema"]],
        index=None,
        placeholder="Choose the target column",
        key=f"nj_target:{ds_id}",
    )
    menu: dict[str, Any] | None = None
    if target:
        if (ds_id, target) not in ss["nj_menu"]:
            try:
                ss["nj_menu"][(ds_id, target)] = {
                    "menu": c.menu(ds_id, target),
                    "info": c.target_suggestion(ds_id, target),
                }
            except ApiError as exc:
                show_error(exc)
        cached = ss["nj_menu"].get((ds_id, target))
        if cached:
            menu, info = cached["menu"], cached["info"]
            share = info.get("class_balance") or {}
            bal = ", " + ", ".join(f"{k} {v:.0%}" for k, v in share.items()) if share else ""
            st.info(f"Task: **{info['task_type']}**{bal}")
            for w in info.get("warnings", []):
                st.warning(plan_view.warning_text(w))

if menu is None:
    for t in tabs[1:]:
        with t:
            st.info("Choose a dataset and a target in step 1 first.")
    st.stop()

if target is None:  # unreachable: menu exists only once a target is chosen
    st.stop()
if "nj_error" in ss:
    show_error(ss.pop("nj_error"))

# --- 2 Preset -------------------------------------------------------------------------------------
with tabs[1]:
    presets = menu["presets"]
    notes = {
        p: ", ".join(f"{k}={v}" for k, v in flatten(menu["preset_values"].get(p, {})).items())
        or "standard settings"
        for p in presets
    }
    ss.setdefault("nj_preset", "balanced" if "balanced" in presets else presets[0])
    preset = st.radio(
        "Preset", presets, key="nj_preset", captions=[notes[p] for p in presets], horizontal=True
    )
    saved = {p["id"]: p["name"] for p in menu["saved_presets"]}
    if saved:
        pid = st.selectbox(
            "Or start from one of your saved presets", list(saved), format_func=saved.get
        )
        st.button("Load it", on_click=load_saved, args=(pid,))
    job_name = st.text_input("Job name (optional)", key="nj_name")

task = menu["task_type_detected"]
prefix = f"nj{ss['nj_epoch']}:{preset}:{task}"  # a new preset or task starts from fresh defaults
initial = {**effective_defaults(menu, preset), **ss["nj_loaded"]}
values: dict[str, Any] = {}
with tabs[0]:
    values |= render_section(menu, "dataset", initial, prefix, target=target)
with tabs[2]:
    values |= render_section(menu, "cleaning", initial, prefix)
with tabs[3]:
    values |= render_section(menu, "preprocessing", initial, prefix)
with tabs[4]:
    overrides = column_overrides.render(menu, target, f"nj_ovr:{ds_id}:{target}")
with tabs[5]:
    algo = fields_of(menu, "algorithms")[0]
    auto = st.checkbox(
        "Let the preset choose the algorithms (recommended)",
        value="algorithms" not in ss["nj_loaded"],
        key=f"{prefix}:auto_algos",
    )
    if not auto:
        values["algorithms"] = render_field(
            algo, ss["nj_loaded"].get("algorithms", algo.get("default")), f"{prefix}:algorithms", []
        )
    st.dataframe(
        pd.DataFrame(
            [
                {
                    "algorithm": a["label"],
                    "speed": a.get("speed"),
                    "interpretability": a.get("interpretability"),
                    "about": a.get("help"),
                }
                for a in algo["choices"]
            ]
        ),
        hide_index=True,
        use_container_width=True,
    )
with tabs[6]:
    values |= render_section(menu, "tuning", initial, prefix)
    values |= render_section(menu, "evaluation", initial, prefix)
with tabs[7]:
    for section in ("eda", "explainability", "output"):
        st.subheader(section.capitalize())
        values |= render_section(menu, section, initial, prefix)

# --- 9 Review & run -------------------------------------------------------------------------------
with tabs[8]:
    payload = build_payload(
        menu, preset, values, {"dataset_id": ds_id, "target": target}, overrides, job_name or None
    )
    sig = json.dumps(payload, sort_keys=True, default=str)
    with st.expander("What will be sent"):
        st.json(payload)
    if st.button("Check the plan"):
        try:
            ss["nj_plan"] = {"sig": sig, "plan": c.plan(payload), "errors": []}
        except ApiError as exc:
            if exc.status != 422:
                show_error(exc)
                st.stop()
            ss["nj_plan"] = {
                "sig": sig,
                "plan": None,
                "errors": exc.errors or [{"message": exc.detail}],
            }
    checked: dict[str, Any] = ss.get("nj_plan") or {}
    fresh = checked.get("sig") == sig
    if checked and not fresh:
        st.info("You changed something since the last check. Check the plan again before running.")
    elif not checked:
        st.caption("Check the plan to see what will happen to each column. Then Run unlocks.")
    if fresh and checked["errors"]:
        plan_view.render_errors(checked["errors"])
    elif fresh:
        plan_view.render(checked["plan"])
    if st.button("Run", type="primary", disabled=not (fresh and not checked["errors"])):
        try:
            ss["nj_job"] = c.create_job(payload)["id"]
        except ApiError as exc:
            show_error(exc)
    if ss.get("nj_job"):
        st.success(f"Job {ss['nj_job']} is on its way.")
        status = guard(c.job_status, ss["nj_job"])
        st.caption(f"Status: {status['status']}")
        st.dataframe(pd.DataFrame(status["stages"])[["stage", "status"]], hide_index=True)
        go(
            "Open Job Progress",
            "pages/4_Job_Progress.py",
            "Job Progress",
            ss["nj_job"],
            "nj_to_progress",
        )
        st.button("Refresh status")
    st.divider()
    pname = st.text_input("Save these choices as a preset", key="nj_pname")
    if st.button("Save preset", disabled=not pname):
        guard(c.save_preset, pname, preset_config(payload))
        ss["nj_menu"].clear()  # the saved-preset list changed
        st.success(f"Saved preset '{pname}'.")
