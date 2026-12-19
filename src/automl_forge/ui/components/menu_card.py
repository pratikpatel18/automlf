"""Menu Card renderer (MENU_CARD.md §1): draws whatever `GET /options/menu` describes.

Nothing here knows an option by name. Fields come as `{key: "tuning.mode", type, choices, ...}`;
the payload sent to `POST /jobs` holds only the values the user changed, because the server fills
the rest from the preset (so picking "thorough" is not undone by sending balanced defaults).
"""

from __future__ import annotations

from typing import Any

import streamlit as st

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


def _labels(choices: list[dict[str, Any]]) -> dict[Any, str]:
    return {c["value"]: c["label"] for c in choices}


def _widget(
    f: dict[str, Any], initial: Any, key: str, columns: list[str]
) -> tuple[Any, dict[str, Any] | None]:
    """Draws one field. Returns (value, the selected choice for its help text)."""
    label, kind = f["label"], f["type"]
    if kind == "select":
        usable = [c for c in f["choices"] if not c.get("disabled")]
        values = [c["value"] for c in usable]
        labels = _labels(usable)
        index = values.index(initial) if initial in values else 0
        value = st.selectbox(label, values, index=index, format_func=labels.get, key=key)
        return value, next((c for c in f["choices"] if c["value"] == value), None)
    if kind == "multiselect":
        labels = _labels(f["choices"])
        keep = [v for v in (initial or []) if v in labels]
        return st.multiselect(
            label, list(labels), default=keep, format_func=labels.get, key=key
        ), None
    if kind == "bool":
        return st.checkbox(label, value=bool(initial), key=key), None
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
        ), None
    if kind == "list" and f["key"] == "data.exclude_columns":
        return st.multiselect(
            label, columns, default=[c for c in initial or [] if c in columns], key=key
        ), None
    if kind == "list":
        shown = ", ".join(initial or [])
        text = st.text_input(label, value=shown, help="Separate with commas", key=key)
        if text == shown:
            return initial, None  # untouched: keep the exact list (a default token may be "")
        return [t.strip() for t in text.split(",") if t.strip()], None
    text = st.text_input(label, value=initial or "", key=key)
    return text or None, None


def render_field(f: dict[str, Any], initial: Any, key: str, columns: list[str]) -> Any:
    """One field plus its help: what the chosen option does and what we recommend."""
    value, choice = _widget(f, initial, key, columns)
    if choice and choice.get("help"):
        st.caption(choice["help"])
    disabled = [c for c in f.get("choices", []) if c.get("disabled")]
    if disabled:
        st.caption(
            "Not available: "
            + "; ".join(f"{c['label']} ({c.get('disabled_reason')})" for c in disabled)
        )
    if f.get("recommendation_reason"):
        st.caption(f"Suggested: {f['recommended']}. {f['recommendation_reason']}")
    return value


def render_section(
    menu: dict[str, Any],
    section: str,
    initial: dict[str, Any],
    key_prefix: str,
    skip: tuple[str, ...] = (),
    target: str | None = None,
) -> dict[str, Any]:
    """Draws every field of a section; returns {field key: current value}."""
    columns = [
        c["name"] for c in menu["columns"] if c["name"] != target
    ]  # the target is not excludable
    out: dict[str, Any] = {}
    for f in fields_of(menu, section):
        if f["key"] in skip:
            continue
        out[f["key"]] = render_field(f, initial.get(f["key"]), f"{key_prefix}:{f['key']}", columns)
    return out
