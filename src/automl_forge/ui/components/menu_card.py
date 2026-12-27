"""Menu Card renderer (MENU_CARD.md §1): draws whatever `GET /options/menu` describes.

Nothing here knows an option by name. Fields come as `{key: "tuning.mode", type, choices, ...}`;
the payload sent to `POST /jobs` holds only the values the user changed, because the server fills
the rest from the preset (so picking "thorough" is not undone by sending balanced defaults).
"""

from __future__ import annotations

from typing import Any

import streamlit as st

from automl_forge.ui.components.markup import esc, who

SKIP_IN_SAVED_PRESET = ("dataset_id", "target", "name", "column_overrides")  # one job / one dataset


def flatten(d: dict[str, Any], prefix: str = "") -> dict[str, Any]:
    """{"tuning": {"mode": "x"}} -> {"tuning.mode": "x"}. Lists stay values."""
    out: dict[str, Any] = {}
    for k, v in d.items():
        path = f"{prefix}.{k}" if prefix else k
        out.update(flatten(v, path) if isinstance(v, dict) else {path: v})
    return out


def fields_of(menu: dict[str, Any], section: str | None = None) -> list[dict[str, Any]]:
    return [
        f for s in menu["sections"] if section is None or s["key"] == section for f in s["fields"]
    ]


def effective_defaults(menu: dict[str, Any], preset: str) -> dict[str, Any]:
    """Each field's starting value for this preset: schema default, then what the preset sets."""
    out = {f["key"]: f.get("default") for f in fields_of(menu)}
    out.update(flatten(menu.get("preset_values", {}).get(preset, {})))
    return out


def build_payload(
    menu: dict[str, Any],
    preset: str,
    values: dict[str, Any],
    base: dict[str, Any],
    overrides: dict[str, dict[str, str]] | None = None,
    name: str | None = None,
) -> dict[str, Any]:
    """`base` is {dataset_id, target}. Only values that differ from the preset's are sent."""
    start = effective_defaults(menu, preset)
    payload: dict[str, Any] = {**base, "preset": preset}
    if name:
        payload["name"] = name
    for key, value in values.items():
        if key in start and value == start[key]:
            continue
        node = payload
        *parents, leaf = key.split(".")
        for p in parents:
            node = node.setdefault(p, {})
        node[leaf] = value
    if overrides:
        payload["column_overrides"] = overrides
    return payload


def preset_config(payload: dict[str, Any]) -> dict[str, Any]:
    """What 'save as preset' stores: the choices, without anything tied to this dataset."""
    return {k: v for k, v in payload.items() if k not in SKIP_IN_SAVED_PRESET}


def preset_note(menu: dict[str, Any], preset: str) -> str:
    """One sentence on what a preset does, from its real values."""
    start = effective_defaults(menu, preset)
    n = len(menu.get("preset_algorithms", {}).get(preset) or [])
    how = "standard settings" if start["tuning.mode"] == "defaults_only" else "each one tuned"
    return (
        f"{n or 'All'} models, {how}, {start['evaluation.cv_folds']}-fold cross-validation. "
        f"Budget: {start['tuning.budget_minutes']} minutes."
    )


def _labels(choices: list[dict[str, Any]]) -> dict[Any, str]:
    return {c["value"]: c["label"] for c in choices}


def value_text(f: dict[str, Any], value: Any) -> str:
    """An option's value the way its control shows it."""
    if isinstance(value, bool):
        return "on" if value else "off"
    labels = _labels(f.get("choices", []))
    if isinstance(value, list):
        return ", ".join(labels.get(v, str(v)) or '""' for v in value) or "none"
    return labels.get(value, "none" if value is None else str(value))


def _widget(f: dict[str, Any], initial: Any, key: str, columns: list[str]) -> Any:
    """Draws one control and returns its value. The row around it shows the label, except for a
    tick box, which keeps its own so that a click on the words works."""
    label, kind = f["label"], f["type"]
    hide: Any = "collapsed"
    if kind == "select":
        usable = [c for c in f["choices"] if not c.get("disabled")]
        values = [c["value"] for c in usable]
        index = values.index(initial) if initial in values else 0
        return st.selectbox(label, values, index=index, format_func=_labels(usable).get, key=key,
                            label_visibility=hide)  # fmt: skip
    if kind == "multiselect":
        labels = _labels(f["choices"])
        keep = [v for v in (initial or []) if v in labels]
        return st.multiselect(label, list(labels), default=keep, format_func=labels.get, key=key,
                              label_visibility=hide)  # fmt: skip
    if kind == "bool":
        return st.checkbox(label, value=bool(initial), key=key)
    if kind == "number":
        is_int = initial is None or (isinstance(initial, int) and not isinstance(initial, bool))
        cast = int if is_int else float
        lo, hi = f.get("min"), f.get("max")
        return st.number_input(
            label,
            min_value=cast(lo) if lo is not None else None,
            max_value=cast(hi) if hi is not None else None,
            value=cast(initial) if initial is not None else None,
            step=cast(1) if is_int else 0.05,
            key=key,
            label_visibility=hide,
        )
    if kind == "list" and f["key"] == "data.exclude_columns":
        keep = [c for c in initial or [] if c in columns]
        return st.multiselect(label, columns, default=keep, key=key, label_visibility=hide,
                              placeholder="Choose columns")  # fmt: skip
    if kind == "list":
        shown = ", ".join(initial or [])
        text = st.text_input(label, value=shown, key=key, label_visibility=hide)
        if text == shown:
            return initial  # untouched: keep the exact list (a default token may be "")
        return [t.strip() for t in text.split(",") if t.strip()]
    return st.text_input(label, value=initial or "", key=key, label_visibility=hide) or None


def _notes(f: dict[str, Any], value: Any) -> list[str]:
    """Under the control: what the chosen value does, its limits, and our suggestion."""
    if f["type"] == "list" and f["key"] != "data.exclude_columns":
        return ["Separate them with commas."]
    if f["type"] == "number" and f.get("max", 2**31) < 2**31:  # nobody reaches the seed's limit
        return [f"From {f['min']:,} to {f['max']:,}."]
    choices = f.get("choices", [])
    notes = [c["help"] for c in choices if c["value"] == value and c.get("help")]
    off = [f"{c['label']} ({c.get('disabled_reason')})" for c in choices if c.get("disabled")]
    if off:
        notes.append(f"Not available: {'; '.join(off)}")
    if f.get("recommendation_reason") and value != f["recommended"]:
        notes.append(f"Suggested: {value_text(f, f['recommended'])}. {f['recommendation_reason']}")
    return notes


def render_field(f: dict[str, Any], initial: Any, start: Any, key: str, columns: list[str]) -> Any:
    """One option as a row: what it is, a pen mark if the person changed it, the control."""
    about, mark, control = st.columns([6, 1, 5])
    tick = f["type"] == "bool"
    with about if tick else control:
        value = _widget(f, initial, key, columns)
        if notes := _notes(f, value):
            st.html("".join(f'<p class="soft">{esc(n)}</p>' for n in notes))
    name = "" if tick else f"<b>{esc(f['label'])}</b>"
    about.html(f'<p class="option {"tick" if tick else ""}">{name}{esc(f.get("help", ""))}</p>')
    if value != start:
        mark.html(who("user"))
    return value


def render_section(
    menu: dict[str, Any],
    section: str,
    initial: dict[str, Any],
    preset: str,
    key_prefix: str,
    target: str | None = None,
) -> dict[str, Any]:
    """Draws every field of a section; returns {field key: current value}."""
    columns = [
        c["name"] for c in menu["columns"] if c["name"] != target
    ]  # the target is not excludable
    start = effective_defaults(menu, preset)
    with st.container(key=f"options-{section}"):
        return {
            f["key"]: render_field(
                f, initial.get(f["key"]), start[f["key"]], f"{key_prefix}:{f['key']}", columns
            )
            for f in fields_of(menu, section)
        }
