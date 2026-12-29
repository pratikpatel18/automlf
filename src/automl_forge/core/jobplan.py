"""Plan preview (`POST /jobs/plan`): validate a JobConfig and show what the run will do.

It runs the real Cleaner, Splitter and Preprocessor on (a sample of) the data, so the preview is
the plan the job would resolve, not a second implementation (ADR-020 explains the sampling).
Rules V-01…V-15 and warnings W-01…W-07 are checked here; V-16 belongs to the job service.
"""

from typing import Any

import pandas as pd

from automl_forge.core import registry
from automl_forge.core.agents.cleaner import CleaningError, clean
from automl_forge.core.agents.ingestion import take_sample
from automl_forge.core.agents.preprocessor import preprocess, training_stats
from automl_forge.core.agents.profiler import TargetError, suggest_task
from automl_forge.core.agents.splitter import SplitError, apply_split, split
from automl_forge.core.job_config import JobConfig, resolve_defaults
from automl_forge.core.planning import KNN_MAX_ROWS, PlanValidationError, validate_selection

PREVIEW_MAX_ROWS = 50_000  # shortcut: preview samples above this; the real run uses all rows
SAMPLED_MODELS = 20_000  # svm / knn train on at most this many rows (W-03)


def _err(rule: str, message: str) -> dict[str, str]:
    return {"rule": rule, "message": message}


def _warn(code: str, message: str) -> dict[str, str]:
    return {"code": code, "message": message}


def check_columns(df_columns: list[str], cfg: JobConfig) -> list[dict[str, str]]:
    """V-01 and V-12 (the parts that need only the column names)."""
    errors: list[dict[str, str]] = []
    cols, excluded = set(df_columns), cfg.data.exclude_columns
    target_ov = cfg.column_overrides.get(cfg.target)
    if cfg.target not in cols:
        errors.append(_err("V-01", f"Target '{cfg.target}' is not a column of the dataset."))
    if cfg.target in excluded or (target_ov and target_ov.type == "exclude"):
        errors.append(_err("V-01", "The target cannot be excluded."))
    elif target_ov:
        errors.append(_err("V-11", "The target cannot have a column override."))
    for c in excluded:
        if c not in cols:
            errors.append(_err("V-12", f"Excluded column '{c}' does not exist."))
    return errors


def _steps(pipeline: Any, model: str) -> list[str]:
    d = pipeline
    steps = [f"scaling={d.scaling.value}", f"imbalance={d.imbalance.value}"]
    steps += [f"feature_selection={d.feature_selection.value}", f"pca={d.pca.value}"]
    if d.target_transform.value != "none":
        steps.append(f"target_transform={d.target_transform.value}")
    return [*steps, model]


def plan_job(df: pd.DataFrame, config: JobConfig) -> dict[str, Any]:
    """Never raises for a bad config: problems come back under `errors` (empty = runnable)."""
    out: dict[str, Any] = {
        "task_type": None,
        "columns": [],
        "pipelines": {},
        "warnings": [],
        "errors": [],
    }
    errors: list[dict[str, str]] = out["errors"]
    errors += check_columns(list(df.columns), config)
    if errors:
        return out
    try:
        task = suggest_task(df[config.target], config.task_type)["task_type"]
    except TargetError as exc:
        errors.append(_err("V-03" if "V-03" in str(exc) else "V-02", str(exc)))
        return out
    out["task_type"] = task
    cfg = resolve_defaults(config, task)
    metric = cfg.evaluation.metric or ""
    algorithms = cfg.algorithms or []
    seed = cfg.data.seed

    work = df.drop(columns=cfg.data.exclude_columns)
    n = min(cfg.data.sample_rows or len(df), PREVIEW_MAX_ROWS)
    if len(work) > n:
        work = take_sample(work, cfg.target, n, task != "regression", seed)
    try:
        cleaned = clean(work, cfg.target, cfg.cleaning, cfg.column_overrides)
        sp = split(
            cleaned.df,
            cfg.target,
            task,
            test_size=cfg.evaluation.test_size,
            seed=seed,
            cv_folds=cfg.evaluation.cv_folds,
            leakage_action=cfg.cleaning.leakage_suspects,
        )
    except CleaningError as exc:
        errors.append(_err("V-12", str(exc)))
        return out
    except SplitError as exc:
        errors.append(_err("V-03", str(exc)))
        return out

    # the preview works on a sample, but limits that depend on row count apply to the real run
    n_train = int(min(cfg.data.sample_rows or len(df), len(df)) * (1 - cfg.evaluation.test_size))
    X_train, _, y_train, _ = apply_split(cleaned.df, cfg.target, sp)
    types = {c: t for c, t in cleaned.column_types.items() if c in X_train.columns}
    stats = training_stats(X_train, y_train, types, task)
    errors += validate_selection(algorithms, metric, task, stats)
    if len(work) < n_train and _knn_imputation(cfg) and n_train > KNN_MAX_ROWS:
        errors.append(_err("V-08", f"KNN imputation is limited to {KNN_MAX_ROWS:,} training rows."))
    plugins: list[Any] = [registry.get(k) for k in dict.fromkeys(algorithms) if _supports(k, task)]
    plan_audit = []
    if plugins:
        try:
            prep = preprocess(
                X_train,
                y_train,
                types,
                task,
                cfg.preprocessing,
                cfg.column_overrides,
                plugins,
                cv_folds=cfg.evaluation.cv_folds,
                seed=seed,
            )
        except PlanValidationError as exc:
            errors += exc.errors
        else:
            plan_audit = prep.audit
            out["pipelines"] = {
                p.algorithm: _steps(p, p.algorithm) for p in prep.plan.pipelines.values()
            }
            out["warnings"] += prep.plan.warnings
    out["warnings"] += sp.warnings + _extra_warnings(cfg, n_train)
    out["columns"] = _columns(cleaned, sp.audit, plan_audit, cfg.target)
    return out


def _knn_imputation(cfg: JobConfig) -> bool:
    ov = cfg.column_overrides.values()
    return cfg.preprocessing.numeric_imputation == "knn" or any(o.imputation == "knn" for o in ov)


def _supports(key: str, task: str) -> bool:
    try:
        return task in {str(t) for t in registry.get(key).task_types}
    except KeyError:
        return False


def _extra_warnings(cfg: JobConfig, n_train: int) -> list[dict[str, str]]:
    w: list[dict[str, str]] = []
    slow = [k for k in (cfg.algorithms or []) if k in ("svm", "knn")]
    if slow and n_train > SAMPLED_MODELS:
        w.append(
            _warn("W-03", f"{', '.join(slow)} will train on a sample of {SAMPLED_MODELS:,} rows.")
        )
    if cfg.tuning.mode == "defaults_only" and cfg.tuning.budget_minutes >= 30:
        w.append(_warn("W-04", "Tuning is off, so most of the time budget will go unused."))
    keep_rows = [k for k in (cfg.algorithms or []) if k in ("svm", "knn")]
    keep_rows += ["KNN imputation"] if _knn_imputation(cfg) else []
    if keep_rows and not cfg.output.include_cleaned_data:
        names = ", ".join(keep_rows)
        w.append(
            _warn(
                "W-07",
                f"The ZIP leaves the data out, but the model file itself keeps training rows with: "
                f"{names}. Do not use them if nobody may see the data.",
            )
        )
    return w


def _columns(
    cleaned: Any, split_audit: list[Any], prep_audit: list[Any], target: str
) -> list[dict[str, Any]]:
    """One entry per original column: its final type and every step with who decided it."""
    steps: dict[str, list[dict[str, str]]] = {}
    dropped: set[str] = set()
    for a in [*cleaned.audit, *split_audit, *prep_audit]:
        if a.column is None:
            continue
        step = {"action": a.action, "decided_by": a.decided_by, "reason": a.reason}
        if detail := a.params.get("strategy") or a.params.get("to"):
            step["detail"] = str(detail)  # which filler, cap or type
        steps.setdefault(a.column, []).append(step)
        if a.action == "drop_column":
            dropped.add(a.column)
    names = list(dict.fromkeys([*steps, *cleaned.column_types]))
    return [
        {
            "name": n,
            # a date is gone after cleaning without being dropped: its parts took its place
            "final_type": "dropped" if n in dropped else cleaned.column_types.get(n, "datetime"),
            "steps": steps.get(n, []),
        }
        for n in names
        if n != target
    ]
