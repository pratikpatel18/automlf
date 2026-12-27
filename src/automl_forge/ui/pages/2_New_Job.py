"""New Job: the Menu Card wizard (MENU_CARD.md §1). Nine steps, rendered from `/options/menu`."""

import json
from typing import Any

import streamlit as st

from automl_forge.ui.api_client import ApiError
from automl_forge.ui.components import column_overrides, plan_view
from automl_forge.ui.components.markup import table, who
from automl_forge.ui.components.menu_card import (
    build_payload,
    effective_defaults,
    fields_of,
    flatten,
    preset_config,
    preset_note,
    render_section,
    value_text,
)
from automl_forge.ui.session import (
    go,
    guard,
    nice,
    open_page,
    page,
    require_login,
    show_error,
)

STEPS = [  # tab, heading, what the step is for
    ("1 Data", "Data and target", "Pick a table, then the column you want to predict."),
    ("2 Preset", "Start from a preset", "It sets every option. You can change any of them after."),
    ("3 Cleaning", "Clean the table", "This fixes the table itself, before any model sees it."),
    (
        "4 Preprocessing",
        "Prepare the columns",
        "Learned from the training rows only, so the final test stays honest.",
    ),
    (
        "5 Columns",
        "Decide single columns yourself",
        "Auto decides each column and explains it in the plan. "
        "What you set here wins over every other step.",
    ),
    ("6 Models", "Models to try", "The best one is chosen by cross-validation."),
    ("7 Tuning", "Tuning and scoring", "How hard to look for good settings, and what good means."),
    ("8 Output", "Charts, explanations and files", "What you get at the end."),
    ("9 Review & run", "Review and run", "See what will happen to every column, then start."),
]

page("New Job")
c = require_login()
st.title("New job")
ss = st.session_state
ss.setdefault("nj_epoch", 0)
ss.setdefault("nj_menu", {})
ss.setdefault("nj_loaded", {})
datasets = [d for d in guard(c.list_datasets) if d["status"] == "ready"]
if not datasets:
    st.info("A job needs a table to learn from. Add one first.")
    go("Add a table", "pages/1_Datasets.py", "Datasets", type="primary")
    st.stop()
tabs = st.tabs([name for name, _, _ in STEPS])
for tab, (_, title, about) in zip(tabs, STEPS, strict=True):
    with tab:
        st.header(title)
        st.markdown(about)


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


def target_text(info: dict[str, Any]) -> str:
    """What kind of answer the model will give, from the target's own values."""
    share = info.get("class_balance") or {}
    if not share:
        return "The model will predict **a number** (regression)."
    if len(share) == 2:
        both = " or ".join(f"**{k}** ({v:.0%} of rows)" for k, v in share.items())
        return f"The model will predict one of two answers: {both}."
    top, v = max(share.items(), key=lambda kv: kv[1])
    return (
        f"The model will predict one of **{len(share)} answers**. "
        f"The most common is {top} ({v:.0%} of rows)."
    )


# --- 1 Data ---------------------------------------------------------------------------------------
with tabs[0]:
    ids = [d["id"] for d in datasets]
    names = {d["id"]: d["name"] for d in datasets}
    start = ss.get("dataset_id")
    a, b = st.columns(2, gap="large")
    ds_id = a.selectbox(
        "Dataset",
        ids,
        index=ids.index(start) if start in ids else 0,
        format_func=names.get,
        key="nj_dataset",
    )
    ss["dataset_id"] = ds_id
    detail = guard(c.get_dataset, ds_id)
    target = b.selectbox(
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
                with st.spinner("Reading the column..."):
                    ss["nj_menu"][(ds_id, target)] = {
                        "menu": c.menu(ds_id, target),
                        "info": c.target_suggestion(ds_id, target),
                    }
            except ApiError as exc:
                show_error(exc)
        cached = ss["nj_menu"].get((ds_id, target))
        if cached:
            menu, info = cached["menu"], cached["info"]
            st.info(target_text(info))
            for w in info.get("warnings", []):
                st.warning(plan_view.warning_text(w))

if menu is None or target is None:  # the menu exists only once a target is chosen
    for t in tabs[1:]:
        with t:
            st.info("Choose a dataset and a target in step 1 first.")
    st.stop()
if "nj_error" in ss:
    show_error(ss.pop("nj_error"))

# --- 2 Preset -------------------------------------------------------------------------------------
with tabs[1]:
    presets = menu["presets"]
    ss.setdefault("nj_preset", "balanced" if "balanced" in presets else presets[0])
    preset = st.radio(
        "Preset",
        presets,
        key="nj_preset",
        captions=[preset_note(menu, p) for p in presets],
        format_func=str.capitalize,
        horizontal=True,
        label_visibility="collapsed",
    )
    saved = {p["id"]: p["name"] for p in menu["saved_presets"]}
    if saved:
        with st.container(key="bar-preset"):
            pid = st.selectbox("Or one of your saved presets", list(saved), format_func=saved.get)
            st.button("Load it", on_click=load_saved, args=(pid,))

task = menu["task_type_detected"]
prefix = f"nj{ss['nj_epoch']}:{preset}:{task}"  # a new preset or task starts from fresh defaults
defaults = effective_defaults(menu, preset)
initial = {**defaults, **ss["nj_loaded"]}
values: dict[str, Any] = {}
for step, section in (
    (0, "dataset"),
    (2, "cleaning"),
    (3, "preprocessing"),
    (6, "tuning"),
    (6, "evaluation"),
    (7, "eda"),
    (7, "explainability"),
    (7, "output"),
):
    with tabs[step]:
        values |= render_section(menu, section, initial, preset, prefix, target)
with tabs[4]:
    overrides = column_overrides.render(menu, target, f"nj_ovr:{ds_id}:{target}")
with tabs[5]:
    algo = fields_of(menu, "algorithms")[0]
    labels = {a["value"]: a["label"] for a in algo["choices"]}
    auto = st.checkbox(
        "Let the preset choose the models (recommended)",
        value="algorithms" not in ss["nj_loaded"],
        key=f"{prefix}:auto_algos",
    )
    tried = menu.get("preset_algorithms", {}).get(preset) or []
    if not auto:
        first = [k for k in ss["nj_loaded"].get("algorithms") or tried if k in labels]
        tried = values["algorithms"] = st.multiselect(
            "Your models", list(labels), first, format_func=labels.get, key=f"{prefix}:algorithms"
        )
    mark = who("auto" if auto else "user")
    st.html(
        table(
            ["Model", "In this run", "How it works", "Speed", "Interpretability"],
            (
                [
                    a["label"],
                    mark if a["value"] in tried else "",
                    a.get("help", ""),
                    a.get("speed", ""),
                    a.get("interpretability", ""),
                ]
                for a in algo["choices"]
            ),
            kind="wide",
        )
    )

# --- 9 Review & run -------------------------------------------------------------------------------
with tabs[8]:
    bar = st.container(key="bar-run")
    job_name = bar.text_input("Job name (optional)", key="nj_name")
    payload = build_payload(
        menu, preset, values, {"dataset_id": ds_id, "target": target}, overrides, job_name or None
    )
    sig = json.dumps(payload, sort_keys=True, default=str)
    if bar.button("Check the plan"):
        try:
            with st.spinner("Trying the plan on your data..."):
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
    ready = fresh and not checked["errors"]
    if bar.button("Run", type="primary", disabled=not ready):
        try:
            job = c.create_job(payload)
            del ss["nj_plan"]  # a second click must not start the same job twice
            open_page("pages/4_Job_Progress.py", "Job Progress", job["id"])
        except ApiError as exc:
            show_error(exc)

    changed = [
        f"{f['label']}: **{value_text(f, values[f['key']])}**"
        for f in fields_of(menu)
        if f["key"] in values and values[f["key"]] != defaults[f["key"]]
    ]
    if changed:
        st.markdown(
            f"**{preset.capitalize()}** preset, with your changes:\n\n- " + "\n- ".join(changed)
        )
    else:
        st.markdown(f"Every option is set by the **{preset.capitalize()}** preset.")
    if checked and not fresh:
        st.info("You changed something since the last check. Check the plan again to unlock Run.")
    elif not checked:
        st.info("Check the plan to unlock Run.")
    elif ready:
        plan_view.render(checked["plan"], nice, target)
    else:
        plan_view.render_errors(checked["errors"])

    with st.expander("Save these choices as a preset"):
        bar = st.container(key="bar-save")
        pname = bar.text_input("Preset name", key="nj_pname")
        if bar.button("Save preset", disabled=not pname):
            guard(c.save_preset, pname, preset_config(payload))
            ss["nj_menu"].clear()  # the saved-preset list changed
            st.success(f"Saved preset '{pname}'.")
    with st.expander("See the request this sends to the API"):
        st.json(payload)
