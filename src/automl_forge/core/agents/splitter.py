"""Splitter agent (AGENTS.md §5): seeded hold-out split; leakage suspects from train rows only."""

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import pandas as pd
from sklearn.metrics import balanced_accuracy_score, r2_score
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

from automl_forge.core.context import AuditEntry

CORR_LIMIT = 0.98
TREE_ACCURACY_LIMIT = 0.99
TREE_R2_LIMIT = 0.98
TREE_SAMPLE_ROWS = 50_000  # shortcut: the single-feature tree test sees at most this many rows
STAGE = "split"


class SplitError(ValueError):
    """The data cannot be split into usable train/test parts (validation rule V-03)."""


@dataclass
class SplitResult:
    train_idx: list[int]
    test_idx: list[int]
    stratified: bool
    dropped: list[str] = field(default_factory=list)
    suspects: list[dict[str, Any]] = field(default_factory=list)
    audit: list[AuditEntry] = field(default_factory=list)
    warnings: list[dict[str, str]] = field(default_factory=list)


def find_leakage_suspects(
    X_train: pd.DataFrame, y_train: pd.Series, task_type: str, seed: int = 42
) -> list[dict[str, Any]]:
    """Features that (almost) give the target away. Uses the rows it is given, nothing else.

    A numeric feature with |corr| > 0.98, or any single feature a depth-3 tree predicts the target
    from with balanced accuracy > 0.99 (classification) or R² > 0.98 (regression).
    """
    regression = task_type == "regression"
    y_num = (
        y_train.astype("float64")
        if regression
        else pd.Series(pd.factorize(y_train)[0], index=y_train.index)
    )
    sample = (
        X_train.index
        if len(X_train) <= TREE_SAMPLE_ROWS
        else X_train.sample(TREE_SAMPLE_ROWS, random_state=seed).index
    )
    found: list[dict[str, Any]] = []
    for col in X_train.columns:
        x = X_train[col]
        numeric = pd.api.types.is_numeric_dtype(x) and not pd.api.types.is_bool_dtype(x)
        if numeric and task_type != "multiclass" and x.nunique() > 1:
            r = abs(float(x.astype("float64").corr(y_num)))
            if r > CORR_LIMIT:
                found.append(
                    {
                        "column": col,
                        "reason": f"|corr| with target = {r:.3f} > {CORR_LIMIT}",
                        "score": r,
                    }
                )
                continue
        values = (
            x.astype("float64").fillna(x.median() if numeric else 0.0)
            if numeric
            else pd.Series(pd.factorize(x)[0], index=x.index)
        )
        xs, ys = values.loc[sample].to_numpy().reshape(-1, 1), y_train.loc[sample]
        if regression:
            pred = DecisionTreeRegressor(max_depth=3, random_state=seed).fit(xs, ys).predict(xs)
            score, limit, name = r2_score(ys, pred), TREE_R2_LIMIT, "R²"
        else:
            pred = DecisionTreeClassifier(max_depth=3, random_state=seed).fit(xs, ys).predict(xs)
            score, limit, name = (
                balanced_accuracy_score(ys, pred),
                TREE_ACCURACY_LIMIT,
                "balanced accuracy",
            )
        if score > limit:
            found.append(
                {
                    "column": col,
                    "reason": f"alone predicts the target ({name} {score:.3f} > {limit})",
                    "score": float(score),
                }
            )
    return found


def split(
    df: pd.DataFrame,
    target: str,
    task_type: str,
    *,
    test_size: float = 0.2,
    seed: int = 42,
    cv_folds: int = 5,
    leakage_action: Literal["drop", "warn"] = "drop",
) -> SplitResult:
    """Hold-out split (stratified for classification). `df` must have a unique index."""
    if target not in df.columns:
        raise SplitError(f"Target column '{target}' not found.")
    if not df.index.is_unique:
        raise SplitError("The data needs a unique row index.")
    classification = task_type in ("binary", "multiclass")
    y = df[target]
    if classification:
        counts = y.value_counts()
        if counts.min() < 2:
            raise SplitError(
                f"V-03: class '{counts.idxmin()}' has fewer than 2 rows; it cannot be split."
            )
    try:
        train_idx, test_idx = train_test_split(
            df.index.to_numpy(),
            test_size=test_size,
            random_state=seed,
            stratify=y if classification else None,
        )
    except ValueError as exc:
        raise SplitError(
            f"V-03: the data cannot be split with test_size={test_size}: {exc}"
        ) from exc
    if classification:
        train_counts = y.loc[train_idx].value_counts()
        if train_counts.min() < cv_folds:
            raise SplitError(
                f"V-03: class '{train_counts.idxmin()}' has {train_counts.min()} training rows; "
                f"cross-validation with {cv_folds} folds needs at least {cv_folds}."
            )
    features = [c for c in df.columns if c != target]
    suspects = find_leakage_suspects(df.loc[train_idx, features], y.loc[train_idx], task_type, seed)
    res = SplitResult(
        sorted(map(int, train_idx)), sorted(map(int, test_idx)), classification, suspects=suspects
    )
    kind = "stratified" if classification else "shuffled"
    reason = f"{len(train_idx):,} / {len(test_idx):,}, {kind}, seed {seed}"
    params = {
        "train": len(train_idx),
        "test": len(test_idx),
        "stratified": classification,
        "seed": seed,
    }
    res.audit.append(AuditEntry(STAGE, "split", None, "system", reason, params))
    for s in suspects:
        if leakage_action == "drop":
            res.dropped.append(s["column"])
            res.audit.append(
                AuditEntry(
                    STAGE,
                    "drop_column",
                    s["column"],
                    "user",
                    f"Leakage suspect: {s['reason']}",
                    {"rule": "leakage"},
                )
            )
        else:
            res.audit.append(
                AuditEntry(
                    STAGE,
                    "leakage_suspect",
                    s["column"],
                    "user",
                    f"Kept (leakage_suspects=warn): {s['reason']}",
                    {"rule": "leakage"},
                )
            )
            res.warnings.append(
                {"code": "W-05", "message": f"'{s['column']}' looks like a leak: {s['reason']}."}
            )
    if len(features) - len(res.dropped) < 1:
        raise SplitError("No feature columns remain after dropping leakage suspects.")
    return res


def save_split(result: SplitResult, folder: Path) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "split_indices.json"
    path.write_text(
        json.dumps({"train": result.train_idx, "test": result.test_idx}), encoding="utf-8"
    )
    return path


def apply_split(
    df: pd.DataFrame, target: str, result: SplitResult
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """(X_train, X_test, y_train, y_test) with the dropped leakage suspects removed."""
    X = df.drop(columns=[target, *result.dropped])
    return (
        X.loc[result.train_idx],
        X.loc[result.test_idx],
        df.loc[result.train_idx, target],
        df.loc[result.test_idx, target],
    )
