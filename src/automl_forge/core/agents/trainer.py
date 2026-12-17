"""Trainer agent, stage `train` (AGENTS.md §7).

`train_algorithm` is the one path every plugin goes through: sample if the plugin caps rows,
cross-validate, refit on the whole training split, evaluate once on the test split, measure speed
and size, save `pipeline.joblib`. It never raises for a model problem: a plugin that blows up
comes back as a `failed` result so the other algorithms keep going.

Phase 11 trains one trial (the plugin's default params). Phase 12 adds Optuna around `fit_trial`.
"""

import io
import statistics
import time
import traceback
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import joblib
import numpy as np
import pandas as pd
import structlog
from sklearn.base import BaseEstimator, clone
from sklearn.model_selection import KFold, StratifiedKFold, train_test_split
from sklearn.preprocessing import LabelEncoder

from automl_forge.core import metrics
from automl_forge.core.registry.base import AlgorithmPlugin, TaskType
from automl_forge.core.tuning import TuningSpec, tune

log = structlog.get_logger()
LATENCY_ROWS = 1000
LATENCY_REPEATS = 5


@dataclass
class ModelResult:
    algorithm: str
    status: Literal["succeeded", "failed"]
    params: dict[str, Any] = field(default_factory=dict)
    cv_scores: list[float | None] = field(default_factory=list)
    n_trials: int = 1
    n_pruned: int = 0
    tuning_stopped: str | None = None  # why tuning ended (see tuning.Stop)
    trials: list[dict[str, Any]] = field(default_factory=list)
    cv_mean: float | None = None
    cv_std: float | None = None
    test_metrics: dict[str, float | None] = field(default_factory=dict)
    fit_seconds: float | None = None
    latency_ms_per_1000: float | None = None
    size_bytes: int | None = None
    sampled_rows: int | None = None  # set when max_train_rows cut the training split
    classes: list[str] | None = None  # label i is classes[i]; the pipeline predicts integers
    model_path: str | None = None
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return dict(self.__dict__)


def encode_labels(y_train: pd.Series, y_test: pd.Series) -> tuple[Any, Any, list[str]]:
    """Classes -> 0..k-1 (XGBoost needs it). The mapping travels with the model."""
    enc = LabelEncoder().fit(y_train.astype(str))
    return enc.transform(y_train.astype(str)), enc.transform(y_test.astype(str)), list(enc.classes_)


def sample_train(
    X: pd.DataFrame, y: Any, task: str, limit: int | None, seed: int
) -> tuple[pd.DataFrame, Any, int | None]:
    """Stratified for classification. Returns (X, y, rows_used or None when nothing was cut)."""
    if limit is None or len(X) <= limit:
        return X, y, None
    stratify = y if task != "regression" else None
    idx, _ = train_test_split(
        np.arange(len(X)), train_size=limit, stratify=stratify, random_state=seed
    )
    idx.sort()
    y_s = y[idx] if isinstance(y, np.ndarray) else y.iloc[idx]
    return X.iloc[idx], y_s, limit


def _predict_scores(model: Any, X: pd.DataFrame) -> tuple[Any, Any, Any]:
    pred = model.predict(X)
    scores, kind = metrics.get_scores(model, X)
    return pred, scores, kind


def cross_validate(
    pipeline: BaseEstimator,
    X: pd.DataFrame,
    y: Any,
    task: str,
    metric: str,
    folds: int,
    seed: int,
    on_fold: Callable[[int, list[float | None]], None] | None = None,
) -> list[float | None]:
    """The ranking metric on each validation fold. Every fold gets a fresh, unfitted clone.

    `on_fold(i, scores_so_far)` runs after each fold; the tuner uses it to prune or stop."""
    cv: Any = (
        KFold(folds, shuffle=True, random_state=seed)
        if task == "regression"
        else StratifiedKFold(folds, shuffle=True, random_state=seed)
    )
    y_arr = np.asarray(y)
    out: list[float | None] = []
    for tr, va in cv.split(X, y_arr):
        model = clone(pipeline).fit(X.iloc[tr], y_arr[tr])
        pred, scores, kind = _predict_scores(model, X.iloc[va])
        out.append(metrics.compute(metric, task, y_arr[va], pred, scores, kind))
        if on_fold:
            on_fold(len(out) - 1, out)
    return out


def measure_latency(model: Any, X: pd.DataFrame) -> float:
    """Median over a few runs of predicting up to 1,000 rows, scaled to ms per 1,000 rows."""
    batch = X.head(LATENCY_ROWS)
    times = []
    for _ in range(LATENCY_REPEATS):
        t0 = time.perf_counter()
        model.predict(batch)
        times.append(time.perf_counter() - t0)
    return statistics.median(times) * 1000 * LATENCY_ROWS / max(len(batch), 1)


def train_algorithm(
    plugin: AlgorithmPlugin,
    make_pipeline: Any,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    task: str,
    *,
    metric: str,
    cv_folds: int = 5,
    seed: int = 42,
    out_dir: Path | None = None,
    params: dict[str, Any] | None = None,
    tuning: TuningSpec | None = None,
) -> ModelResult:
    """`make_pipeline(plugin, estimator)` comes from the Preprocessor. Never raises.

    `tuning=None` trains the plugin's default params once (or `params` merged over them)."""
    result = ModelResult(plugin.key, "failed")
    try:
        return _train(plugin, make_pipeline, X_train, y_train, X_test, y_test, task, metric,
                      cv_folds, seed, out_dir, params, tuning, result)  # fmt: skip
    except Exception as exc:  # isolation: one broken algorithm must not stop the others
        log.warning("train_failed", algorithm=plugin.key, error=str(exc))
        result.status = "failed"
        result.error = f"{type(exc).__name__}: {exc}"[:500]
        result.model_path = None
        log.debug("train_traceback", tb=traceback.format_exc())
        return result


def _train(
    plugin: AlgorithmPlugin,
    make_pipeline: Any,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    task: str,
    metric: str,
    cv_folds: int,
    seed: int,
    out_dir: Path | None,
    params: dict[str, Any] | None,
    tuning: TuningSpec | None,
    result: ModelResult,
) -> ModelResult:
    if task == "regression":
        y_tr, y_te = y_train.to_numpy(dtype=float), y_test.to_numpy(dtype=float)
    else:
        y_tr, y_te, result.classes = encode_labels(y_train, y_test)
    X_fit, y_fit, result.sampled_rows = sample_train(
        X_train, y_tr, task, plugin.max_train_rows, seed
    )
    task_type = TaskType(task)

    def build(p: dict[str, Any]) -> BaseEstimator:
        return make_pipeline(plugin, plugin.build(task_type, p, seed))

    if tuning is None:
        result.params = {**plugin.default_params(task_type), **(params or {})}
        result.cv_scores = cross_validate(
            build(result.params), X_fit, y_fit, task, metric, cv_folds, seed
        )
    else:

        def evaluate(p: dict[str, Any], on_fold: Any) -> list[float | None]:
            return cross_validate(build(p), X_fit, y_fit, task, metric, cv_folds, seed, on_fold)

        out = tune(plugin, task, metric, seed, evaluate, tuning)
        result.params, result.cv_scores = out.params, out.cv_scores
        result.n_trials, result.n_pruned = out.n_trials, out.n_pruned
        result.tuning_stopped, result.trials = out.stopped, out.trials
    pipeline = build(result.params)
    scored = [s for s in result.cv_scores if s is not None]
    if scored:
        result.cv_mean = float(np.mean(scored))
        result.cv_std = float(np.std(scored))

    t0 = time.perf_counter()
    model = pipeline.fit(X_fit, y_fit)
    result.fit_seconds = time.perf_counter() - t0

    pred, scores, kind = _predict_scores(model, X_test)
    result.test_metrics = metrics.compute_all(task, y_te, pred, scores, kind)
    result.latency_ms_per_1000 = measure_latency(model, X_test)

    buf = io.BytesIO()
    joblib.dump(model, buf)
    result.size_bytes = buf.getbuffer().nbytes
    if out_dir is not None:
        folder = out_dir / plugin.key
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "pipeline.joblib").write_bytes(buf.getvalue())
        result.model_path = str(folder / "pipeline.joblib")
    result.status = "succeeded"
    return result
