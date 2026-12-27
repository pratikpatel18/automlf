"""Profiler: type inference (AGENTS.md §3), column statistics, and the light profile at upload.

Works on in-memory copies only; the input frame is never modified.
"""

import re
import warnings
from typing import Any

import numpy as np
import pandas as pd

DEFAULT_MISSING_TOKENS = ("", "NA", "N/A", "null", "?", "-")
_BOOL_PAIRS = ({"0", "1"}, {"true", "false"}, {"yes", "no"}, {"y", "n"})
_ID_WORDS = {"id", "uuid", "key", "code", "no", "number"}
_TYPE_SAMPLE = 2000  # values examined by the datetime/number parse checks
HIST_BINS = 20


class ProfileError(ValueError):
    """The data cannot be profiled (empty frame)."""


def normalize_tokens(s: pd.Series, tokens: tuple[str, ...] = DEFAULT_MISSING_TOKENS) -> pd.Series:
    """Text columns: trim, and turn placeholder tokens into NaN. Other dtypes pass through."""
    if s.dtype != object:
        return s
    lowered = {t.strip().lower() for t in tokens}
    text = s.map(lambda v: v.strip() if isinstance(v, str) else v)
    return text.mask(text.map(lambda v: isinstance(v, str) and v.lower() in lowered))


def _num_parse_ratio(s: pd.Series) -> float:
    return float(pd.to_numeric(s, errors="coerce").notna().mean()) if len(s) else 0.0


def _is_datetime_text(s: pd.Series) -> bool:
    s = s.head(_TYPE_SAMPLE).astype(str)
    # cheap rejections first: parsing every value as a date is the slowest step of a plan
    if s.str.contains(r"\d").mean() < 0.9:  # dates have digits; names and labels do not
        return False
    if _num_parse_ratio(s) >= 0.95:  # years or codes stored as text stay numeric
        return False
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if pd.to_datetime(s.head(20), errors="coerce", utc=True).notna().mean() < 0.5:
            return False  # shortcut: trusts the first 20 values; a column needs 90% to pass
        parsed = pd.to_datetime(s, errors="coerce", utc=True)
    return bool(parsed.notna().mean() >= 0.9)


def _is_float_text(nn: pd.Series) -> bool:
    """Text that parses as numbers with fractions: floats are never ID-like, even stored as text."""
    nums = pd.to_numeric(nn.head(_TYPE_SAMPLE).astype(str), errors="coerce")
    return bool(nums.notna().mean() >= 0.95 and (nums.dropna() % 1 != 0).any())


def _name_is_id(name: str) -> bool:
    spaced = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", str(name))
    return any(w in _ID_WORDS for w in re.split(r"[^A-Za-z0-9]+", spaced.lower()))


def infer_type(s: pd.Series) -> str:
    """One of constant, boolean, datetime, id_like, text, numeric, categorical.

    Expects placeholder tokens already turned into NaN (see `normalize_tokens`).
    """
    nn = s.dropna()
    n_unique = nn.nunique()
    if n_unique <= 1:
        return "constant"
    if n_unique == 2:
        if pd.api.types.is_bool_dtype(s):
            return "boolean"
        if {str(v).strip().lower() for v in nn.unique()} in _BOOL_PAIRS:
            return "boolean"
    if pd.api.types.is_datetime64_any_dtype(s):
        return "datetime"
    is_text = s.dtype == object or isinstance(s.dtype, pd.CategoricalDtype)
    if is_text and _is_datetime_text(nn):
        return "datetime"
    unique_ratio = n_unique / len(nn)
    avg_len = float(nn.astype(str).str.len().mean()) if is_text else 0.0
    if unique_ratio >= 0.95:
        if is_text and avg_len <= 50 and not _is_float_text(nn):
            return "id_like"
        if pd.api.types.is_integer_dtype(s) and (
            _name_is_id(str(s.name)) or nn.is_monotonic_increasing or nn.is_monotonic_decreasing
        ):
            return "id_like"
    if is_text and avg_len > 50 and unique_ratio >= 0.5:
        return "text"
    if pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s):
        return "numeric" if n_unique > 10 else "categorical"
    if is_text and _num_parse_ratio(nn.astype(str)) >= 0.95:
        return "numeric"
    return "categorical"


def numeric_stats(x: pd.Series) -> dict[str, Any]:
    x = x.dropna().astype("float64")
    if x.empty:
        return {}
    q1, med, q3 = (float(v) for v in x.quantile([0.25, 0.5, 0.75]))
    iqr = q3 - q1
    outliers = float(((x < q1 - 1.5 * iqr) | (x > q3 + 1.5 * iqr)).mean())
    counts, edges = np.histogram(x, bins=HIST_BINS)
    return {
        "mean": float(x.mean()),
        "std": float(x.std()) if len(x) > 1 else 0.0,
        "min": float(x.min()),
        "q1": q1,
        "median": med,
        "q3": q3,
        "max": float(x.max()),
        "skew": float(x.skew()) if len(x) > 2 else 0.0,
        "kurtosis": float(x.kurt()) if len(x) > 3 else 0.0,
        "outlier_pct": outliers,
        "hist_counts": counts.tolist(),
        "hist_edges": [float(e) for e in edges],
    }


def categorical_stats(s: pd.Series, rare_below: float = 0.01) -> dict[str, Any]:
    vc = s.dropna().astype(str).value_counts()
    freq = vc / vc.sum() if len(vc) else vc
    return {
        "top": [[str(k), int(v)] for k, v in vc.head(10).items()],
        "n_levels": int(len(vc)),
        "n_rare_levels": int((freq < rare_below).sum()),
    }


def datetime_stats(s: pd.Series) -> dict[str, Any]:
    d = typed_series(s, "datetime").dropna()
    if d.empty:
        return {}
    # Python datetimes: a pandas Timedelta overflows past ~292 years (e.g. 1700 and 2020)
    span_days = (d.max().to_pydatetime() - d.min().to_pydatetime()).days
    freq = "D" if span_days <= 60 else "M" if span_days <= 5 * 365 else "Y"
    counts = d.dt.tz_localize(None).dt.to_period(freq).value_counts().sort_index()
    return {
        "min": d.min().isoformat(),
        "max": d.max().isoformat(),
        "period": freq,
        "counts": [[str(p), int(c)] for p, c in counts.items()],
    }


def typed_series(s: pd.Series, inferred: str) -> pd.Series:
    """In-memory analysis copy: numeric text parsed to float, datetime text parsed to UTC."""
    if inferred == "numeric" and s.dtype == object:
        return pd.to_numeric(s, errors="coerce")
    if inferred == "datetime" and not pd.api.types.is_datetime64_any_dtype(s):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return pd.to_datetime(s, errors="coerce", utc=True)
    if inferred == "datetime":
        return s if s.dt.tz is not None else s.dt.tz_localize("UTC")
    return s


def profile(
    df: pd.DataFrame,
    sample_rows: int = 100_000,
    seed: int = 0,
    missing_tokens: tuple[str, ...] = DEFAULT_MISSING_TOKENS,
) -> dict[str, Any]:
    """ProfileReport: per-column inferred type + statistics, and dataset-level facts.

    Missing counts use all rows; types and statistics use a sample of at most `sample_rows`.
    """
    if df.shape[0] == 0 or df.shape[1] == 0:
        raise ProfileError("The data has no rows or no columns.")
    n = len(df)
    clean = df.apply(lambda c: normalize_tokens(c, missing_tokens))
    sample = clean if n <= sample_rows else clean.sample(sample_rows, random_state=seed)
    columns: list[dict[str, Any]] = []
    for c in clean.columns:
        inferred = infer_type(sample[c])
        missing = int(clean[c].isna().sum())
        col: dict[str, Any] = {
            "name": c,
            "dtype": str(df[c].dtype),
            "inferred_type": inferred,
            "n_missing": missing,
            "missing_pct": round(missing / n, 6),
            "n_unique": int(sample[c].nunique()),
        }
        if inferred == "numeric":
            col["stats"] = numeric_stats(typed_series(sample[c], inferred))
        elif inferred == "datetime":
            col["stats"] = datetime_stats(sample[c])
        elif inferred in ("categorical", "boolean"):
            col["stats"] = categorical_stats(sample[c])
        columns.append(col)
    type_counts = pd.Series([c["inferred_type"] for c in columns]).value_counts()
    return {
        "n_rows": n,
        "n_cols": df.shape[1],
        "sampled_rows": len(sample),
        "columns": columns,
        "dataset": {
            "memory_mb": round(float(df.memory_usage(deep=True).sum()) / 2**20, 3),
            "duplicate_rows": int(df.duplicated().sum()),
            "missing_pct": round(float(clean.isna().to_numpy().mean()), 6),
            "type_counts": {str(k): int(v) for k, v in type_counts.items()},
        },
    }


def light_profile(
    df: pd.DataFrame, sample_rows: int = 100_000, seed: int = 0
) -> tuple[list[dict[str, object]], dict[str, object]]:
    """Returns (schema for `datasets.schema`, summary for `datasets.profile_summary`)."""
    p = profile(df, sample_rows, seed)
    keys = ("name", "dtype", "inferred_type", "n_missing", "n_unique")
    schema: list[dict[str, object]] = [{k: c[k] for k in keys} for c in p["columns"]]
    return schema, p


MAX_CLASSES = 50
REGRESSION_MIN_UNIQUE = 20  # a numeric target with more unique values than this is regression
LEAKAGE_CORR = 0.98


class TargetError(ValueError):
    """The target cannot be used (validation rule V-03 or a missing/unusable column)."""


def target_labels(y: pd.Series, tokens: tuple[str, ...] = DEFAULT_MISSING_TOKENS) -> pd.Series:
    """Target with placeholder tokens as NaN; numeric text parsed. Rows stay aligned with `y`."""
    y = normalize_tokens(y, tokens)
    if y.dtype == object and _num_parse_ratio(y.dropna().astype(str)) >= 0.95 and y.notna().any():
        return pd.to_numeric(y, errors="coerce")
    return y


def suggest_task(
    y: pd.Series, task_type: str | None = None, tokens: tuple[str, ...] = DEFAULT_MISSING_TOKENS
) -> dict[str, Any]:
    """Task type and class facts for a target column.

    Rules (AGENTS.md §3): numeric with > 20 unique values -> regression; 2 classes -> binary;
    3-50 classes -> multiclass; more than 50 classes (or only 1) -> TargetError (V-03).
    A given `task_type` is checked against the data instead of guessed.
    """
    y = target_labels(y, tokens)
    n_missing = int(y.isna().sum())
    yv = y.dropna()
    if yv.empty:
        raise TargetError("The target column has no values.")
    numeric = pd.api.types.is_numeric_dtype(yv) and not pd.api.types.is_bool_dtype(yv)
    n_unique = int(yv.nunique())
    if task_type == "regression" or (
        task_type is None and numeric and n_unique > REGRESSION_MIN_UNIQUE
    ):
        if not numeric:
            raise TargetError("Regression needs a numeric target.")
        task, n_classes, balance, ratio = "regression", None, None, None
    else:
        if n_unique < 2:
            raise TargetError(
                "The target has only one class; classification needs at least 2 (V-03)."
            )
        if n_unique > MAX_CLASSES:
            raise TargetError(
                f"The target has {n_unique} classes; classification supports at most {MAX_CLASSES} "
                "(V-03). For a numeric target choose regression."
            )
        counts = yv.astype(str).value_counts()
        balance = {str(k): round(float(v) / len(yv), 6) for k, v in counts.items()}
        ratio = round(float(counts.min()) / float(counts.max()), 6)
        n_classes = n_unique
        inferred = "binary" if n_unique == 2 else "multiclass"
        if task_type and task_type != inferred:
            raise TargetError(
                f"task_type '{task_type}' does not fit a target with {n_unique} classes."
            )
        task = inferred
    out: dict[str, Any] = {
        "task_type": task,
        "n_classes": n_classes,
        "class_balance": balance,
        "imbalance_ratio": ratio,
        "target_min": float(yv.min()) if numeric else None,
        "n_missing": n_missing,
    }
    out["warnings"] = target_warnings(out)
    return out


def _warn(code: str, column: str | None, message: str) -> dict[str, Any]:
    return {"code": code, "column": column, "message": message}


def target_warnings(info: dict[str, Any]) -> list[dict[str, Any]]:
    w: list[dict[str, Any]] = []
    if info["n_missing"]:
        w.append(
            _warn(
                "target_missing",
                None,
                f"{info['n_missing']} rows have no target value and will be dropped.",
            )
        )
    if info["imbalance_ratio"] is not None and info["imbalance_ratio"] < 0.2:
        w.append(
            _warn(
                "imbalance",
                None,
                f"Classes are imbalanced (smallest/largest = {info['imbalance_ratio']:.2f}).",
            )
        )
    return w


def column_warnings(
    report: dict[str, Any], target: str | None = None, high_missing: float = 0.6
) -> list[dict[str, Any]]:
    """Informational only: warnings never change the data or the plan."""
    w: list[dict[str, Any]] = []
    for c in report["columns"]:
        name, kind = c["name"], c["inferred_type"]
        if name == target:
            continue
        if c["missing_pct"] > high_missing:
            w.append(_warn("high_missing", name, f"{name} is {c['missing_pct']:.0%} missing."))
        if kind == "constant":
            w.append(_warn("constant", name, f"{name} has a single value."))
        elif kind == "id_like":
            w.append(_warn("id_like", name, f"{name} looks like an identifier."))
        elif kind == "text":
            w.append(_warn("text", name, f"{name} is free text; text columns are not modelled."))
    return w


def leakage_warnings(
    df: pd.DataFrame, report: dict[str, Any], target: str, info: dict[str, Any]
) -> list[dict[str, Any]]:
    """Hint only (full data, target used): |corr| > 0.98 with the target. The Splitter decides.

    shortcut: numeric features vs a numeric or binary target; categorical leaks are not checked.
    """
    y = target_labels(df[target])
    if info["task_type"] == "multiclass":
        return []
    y = (
        pd.to_numeric(y, errors="coerce")
        if info["task_type"] == "regression"
        else pd.Series(pd.factorize(y)[0], index=y.index).where(y.notna())
    )
    w: list[dict[str, Any]] = []
    for c in report["columns"]:
        if c["name"] == target or c["inferred_type"] != "numeric":
            continue
        x = typed_series(normalize_tokens(df[c["name"]]), "numeric")
        r = x.corr(y)
        if pd.notna(r) and abs(r) > LEAKAGE_CORR:
            w.append(
                _warn(
                    "leakage_hint",
                    c["name"],
                    f"{c['name']} is almost identical to the target (|r| = {abs(r):.3f}).",
                )
            )
    return w
