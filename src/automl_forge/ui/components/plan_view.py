"""The plan in words: before Run (`POST /jobs/plan`) and as a finished job used it
(`resolved_plan.json`). `describe` also words the decision log, so one action has one name."""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

import streamlit as st

from automl_forge.ui.components.markup import KIND, esc, head, sheet, table, who

READ_AS = {"numeric": "a number", "categorical": "a category", "boolean": "yes or no",
           "datetime": "a date"}  # fmt: skip
CAP = {"iqr_cap": "Cap outliers by IQR", "zscore_cap": "Cap outliers by z-score",
       "": "Cap outliers"}  # fmt: skip
WORDS: dict[str, str | dict[str, str]] = {  # log action -> words, or words per detail
    "exclude_column": "Leave it out",
    "sample_rows": "Use a sample of the rows",
    "downcast": "Store numbers in less space",
    "set_type": {**{k: f"Read as {v}" for k, v in READ_AS.items()}, "": "Set the type"},
    "keep_column": "Keep it",
    "drop_column": "Drop it",
    "normalize_missing": "Turn placeholders into blanks",
    "drop_rows": "Remove rows with no target",
    "drop_duplicates": "Remove duplicate rows",
    "coerce_numeric": "Turn text into numbers",
    "datetime_features": "Split the date into parts",
    "split": "Set the test rows aside",
    "leakage_suspect": "Keep it, with a warning",
    "impute": {
        "mean": "Fill blanks with the mean",
        "median": "Fill blanks with the median",
        "most_frequent": "Fill blanks with the most common value",
        "constant_zero": "Fill blanks with zero",
        "constant_missing": "Make blanks their own category",
        "knn": "Fill blanks from similar rows",
        "": "Fill blanks",
    },
    "missing_indicator": "Mark where values were missing",
    "encode_onehot": "One-hot encode",
    "encode_ordinal": "Ordinal encode",
    "encode_target": "Target encode",
    "skew_transform": "Even out the skew (Yeo-Johnson)",
    "cap_outliers": CAP,
    "scale": {
        "standard": "Standard scaling",
        "minmax": "Min-max scaling",
        "robust": "Robust scaling",
        "none": "No scaling",
        "": "Scale numbers",
    },
    "imbalance": {
        "class_weight": "Class weights",
        "smote": "SMOTE",
        "undersample": "Undersample",
        "none": "No rebalancing",
        "": "Balance the classes",
    },
    "feature_selection": {
        "variance": "Drop columns that hardly change",
        "mutual_info": "Keep columns by mutual information",
        "model_based": "Keep the columns a forest relies on",
        "none": "Use every column",
        "": "Keep only useful columns",
    },
    "pca": {"off": "No PCA", "": "Combine columns with PCA"},
    "target_transform": {
        "log1p": "Train on log(1 + target)",
        "yeo_johnson": "Train on a power-transformed target",
        "none": "Target as it is",
        "": "Transform the target",
    },
    "permutation_fallback": "Explain by shuffling columns",
    "pdf_unavailable": "Skip the PDF report",
}
Step = dict[str, str]  # {action, detail?, decided_by, reason}


def describe(s: Step) -> str:
    action = s["action"]
    if action == "drop_column" and s["decided_by"] == "user":
        return "Leave it out"
    words = WORDS.get(action, action.replace("_", " ").capitalize())
    if isinstance(words, str):
        return words
    detail = s.get("detail") or ""  # an option added in one file has no words here yet
    return words.get(detail) or f"{words['']}: {detail.replace('_', ' ')}"


def warning_text(w: dict[str, Any]) -> str:
    """Rule codes like W-03 are worth showing; internal ones like `id_like` are not."""
    code = str(w.get("code", ""))
    return f"{code}: {w['message']}" if code.startswith("W-") else str(w["message"])


def render_errors(errors: list[dict[str, Any]]) -> None:
    for e in errors:
        st.error(f"{e.get('rule') or e.get('field') or 'Error'}: {e.get('message')}")


# --- one sheet for both plans ---------------------------------------------------------------------
def merged(steps: list[Step]) -> list[Step]:
    """The same step logged once per model (a cap for svm and for knn) becomes one line."""
    out: dict[tuple[str, str], Step] = {}
    for s in steps:
        key = describe(s), s["decided_by"]
        if key not in out:
            out[key] = dict(s)
        elif s["reason"] not in out[key]["reason"]:
            out[key]["reason"] += f"; {s['reason']}"
    return list(out.values())


def by_user(steps: list[Step]) -> bool:
    return any(s["decided_by"] == "user" for s in steps)


def group_html(name: str, kind: str, steps: list[Step]) -> str:
    """One column or model: its name once, then a line per step."""
    lines = merged(steps) or [{"action": "", "decided_by": "auto", "reason": "Nothing to fix"}]
    first = (
        f'<th scope="rowgroup" rowspan="{len(lines)}">{esc(name)}</th>'
        f'<td class="kind" rowspan="{len(lines)}">{esc(kind)}</td>'
    )
    rows = "</tr><tr>".join(
        f"<td>{esc(describe(s) or 'Use it as it is')}</td>"
        f'<td>{esc(who(s["decided_by"]))}</td><td class="why">{esc(s["reason"])}</td>'
        for s in lines
    )
    return f"<tbody><tr>{first}{rows}</tr></tbody>"


def columns_sheet(
    columns: Iterable[tuple[str, str, list[Step]]], title: str, note: str, will: str
) -> str:
    """The white sheet: (name, type, steps) per column. The person's own decisions come first,
    columns with nothing to do last."""
    rows = sorted(columns, key=lambda c: (not by_user(c[2]), not c[2]))
    mine = sum(by_user(steps) for _, _, steps in rows)
    others = len(rows) - mine
    if mine and others:
        foot = f"You decided {mine} of {len(rows)} columns. Auto decided the other {others}."
    else:
        foot = f"{'You' if mine else 'Auto'} decided all {len(rows)} columns."
    return sheet(
        title,
        note,
        head("Column", "Read as", will, "Decided by", "Why"),
        (group_html(n, KIND.get(t, t), steps) for n, t, steps in rows),
        foot,
    )


# --- before Run -----------------------------------------------------------------------------------
def model_rows(pipelines: dict[str, list[str]], name: Any) -> tuple[list[str], list[list[str]]]:
    """(titles, one row per model). A step no model uses gets no column."""
    titles = {"scale": "Scaling", "imbalance": "Uneven classes", "feature_selection": "Columns",
              "pca": "PCA", "target_transform": "Target"}  # fmt: skip
    steps = {
        algo: {("scale" if k == "scaling" else k): v for k, _, v in (s.partition("=") for s in p)}
        for algo, p in pipelines.items()
    }
    off = ("none", "off")
    used = [k for k in titles if any(p.get(k, "none") not in off for p in steps.values())]

    def cell(k: str, value: str) -> str:
        return describe({"action": k, "detail": value, "decided_by": "auto"})

    return (
        ["Model", *(titles[k] for k in used)],
        [[name(a), *(cell(k, p.get(k, "none")) for k in used)] for a, p in steps.items()],
    )


def render(plan: dict[str, Any], name: Any, target: str) -> None:
    for w in plan.get("warnings", []):
        st.warning(warning_text(w))
    columns = ((c["name"], c["final_type"], c["steps"]) for c in plan["columns"])
    st.html(columns_sheet(columns, "The plan", f"Predict: {target}", "What will happen"))
    st.header("The models it will train")
    st.html(table(*model_rows(plan["pipelines"], name)))


# --- the plan a finished job really used ----------------------------------------------------------
def _step(action: str, d: dict[str, str]) -> Step:
    return {"action": action, "detail": d["value"], "decided_by": d["by"], "reason": d["reason"]}


def column_steps(c: dict[str, Any]) -> list[Step]:
    """The decisions that did something to this column (the same rule as the log's)."""
    out = []
    if (d := c.get("imputation")) and (c["missing_pct"] > 0 or d["by"] == "user"):
        out.append(_step("impute", d))
    if (d := c.get("indicator")) and d["value"] == "on" and c["missing_pct"] > 0:
        out.append(_step("missing_indicator", d))
    if (d := c.get("skew")) and d["value"] != "none":
        out.append(_step("skew_transform", d))
    if d := c.get("encoding"):
        out.append(_step(f"encode_{d['value']}", d))
    return out


def model_steps(p: dict[str, Any]) -> list[Step]:
    out = [_step("scale", p["scaling"])]
    capped: dict[tuple[str, str], list[str]] = {}
    for col, d in p["outliers"].items():
        if d["value"] != "none":
            capped.setdefault((d["value"], d["by"]), []).append(col)
    out += [
        {"action": "cap_outliers", "detail": how, "decided_by": by, "reason": f"In {', '.join(c)}"}
        for (how, by), c in capped.items()
    ]
    out.append(_step("imbalance", p["imbalance"]))
    for action in ("feature_selection", "pca", "target_transform"):
        if p[action]["value"] not in ("none", "off"):
            out.append(_step(action, p[action]))
    return out


def named(steps: list[Step], algo: str, name: Any) -> list[Step]:
    """The planner's reasons use the model's key; people read its name."""
    return [{**s, "reason": s["reason"].replace(algo, name(algo))} for s in steps]


def render_resolved(plan: dict[str, Any], name: Any) -> None:
    for w in plan.get("warnings", []):
        st.warning(warning_text(w) if isinstance(w, dict) else str(w))
    columns = ((n, c["type"], column_steps(c)) for n, c in plan["columns"].items())
    st.html(columns_sheet(columns, "The plan it used", "Learned from the training rows only",
                          "What happened"))  # fmt: skip
    st.header("Each model's own steps")
    st.html(
        sheet(
            "The models",
            "After the columns are ready",
            head("Model", "", "What happened", "Decided by", "Why"),
            (
                group_html(name(a), "", named(model_steps(p), a, name))
                for a, p in plan["pipelines"].items()
            ),
        )
    )


# --- the decision log -----------------------------------------------------------------------------
DECIDED_BY = ("user", "auto", "system")
BEFORE_SPLIT = ("load", "clean", "split")
CUT = (
    '<tr class="cut"><td colspan="5">The test rows are now set aside. '
    "Everything below learned from the training rows only.</td></tr>"
)


def log_rows(log: list[dict[str, Any]], name: Any) -> str:
    """A line per decision, in order, with the point where the test rows leave marked."""
    rows: list[str] = []
    cut = False
    for e in log:
        if not cut and rows and e["stage"] not in BEFORE_SPLIT:
            rows.append(CUT)
            cut = True
        params = e.get("params") or {}
        model, why = "", e["reason"]
        if algo := params.get("algorithm"):
            model, why = name(algo), why.replace(algo, name(algo))
        what = describe({**e, "detail": str(params.get("strategy") or params.get("to") or "")})
        if e["column"] and model:
            what += f" for {model}"
        rows.append(
            f'<tr><th scope="row">{esc(e["column"] or model or "Whole table")}</th>'
            f'<td class="kind">{esc(e["stage"].capitalize())}</td><td>{esc(what)}</td>'
            f'<td>{esc(who(e["decided_by"]))}</td><td class="why">{esc(why)}</td></tr>'
        )
    return "".join(rows)


def log_sheet(log: list[dict[str, Any]], name: Any) -> str:
    you, auto, system = (sum(e["decided_by"] == by for e in log) for by in DECIDED_BY)
    return sheet(
        "The decision log",
        f"{len(log)} decisions: {you} by you, {auto} by Auto, {system} by the system",
        head("Column", "Step", "What happened", "Decided by", "Why"),
        [f"<tbody>{log_rows(log, name)}</tbody>"],
        kind="log",
    )
