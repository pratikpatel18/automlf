"""Metric registry (MENU_CARD.md §10).

Labels are integers 0..k-1. `y_score` is what the model gives besides hard predictions:
probabilities (`score_kind="proba"`, shape (n, k)) or, for models without `predict_proba` such as
SVC, `decision_function` output (`"decision"`; 1-D for binary, (n, k) for multiclass).
A metric that cannot be computed from what is available returns None.
"""

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
from sklearn import metrics as m

ScoreKind = Literal["proba", "decision"] | None
CLASSIFICATION = ("binary", "multiclass")


@dataclass(frozen=True)
class Metric:
    key: str
    display_name: str
    task_types: tuple[str, ...]
    greater_is_better: bool
    needs_proba: bool  # needs scores (probabilities or decision values), not only predictions
    fn: Callable[[Any, Any, Any, ScoreKind], float | None]
    is_default_for: tuple[str, ...] = ()


def _positive_score(y_score: Any) -> Any:
    s = np.asarray(y_score)
    return s[:, 1] if s.ndim == 2 else s


def _softmax(s: Any) -> Any:
    e = np.exp(s - s.max(axis=1, keepdims=True))
    return e / e.sum(axis=1, keepdims=True)


def _roc_auc(y, p, s, kind):  # type: ignore[no-untyped-def]
    return float(m.roc_auc_score(y, _positive_score(s)))


def _pr_auc(y, p, s, kind):  # type: ignore[no-untyped-def]
    return float(m.average_precision_score(y, _positive_score(s)))


def _roc_auc_ovr(y, p, s, kind):  # type: ignore[no-untyped-def]
    probs = np.asarray(s) if kind == "proba" else _softmax(np.asarray(s))
    return float(m.roc_auc_score(y, probs, multi_class="ovr", labels=np.arange(probs.shape[1])))


def _log_loss(y, p, s, kind):  # type: ignore[no-untyped-def]
    if kind != "proba":
        return None  # decision values are not probabilities
    probs = np.asarray(s)
    return float(m.log_loss(y, probs, labels=np.arange(probs.shape[1])))


def _mape(y, p, s, kind):  # type: ignore[no-untyped-def]
    if np.any(np.asarray(y) == 0):
        return None  # undefined with zeros in the target (V-05)
    return float(m.mean_absolute_percentage_error(y, p))


def _simple(
    fn: Callable[..., float], **kw: Any
) -> Callable[[Any, Any, Any, ScoreKind], float | None]:
    return lambda y, p, s, kind: float(fn(y, p, **kw))


def _rmse(y, p, s, kind):  # type: ignore[no-untyped-def]
    return float(np.sqrt(m.mean_squared_error(y, p)))


B, M, R = ("binary",), ("multiclass",), ("regression",)
BM = CLASSIFICATION
_ALL = [
    Metric("roc_auc", "ROC AUC", B, True, True, _roc_auc, B),
    Metric("pr_auc", "PR AUC (average precision)", B, True, True, _pr_auc),
    Metric("f1", "F1", B, True, False, _simple(m.f1_score, zero_division=0)),
    Metric("accuracy", "Accuracy", BM, True, False, _simple(m.accuracy_score)),
    Metric(
        "balanced_accuracy",
        "Balanced accuracy",
        BM,
        True,
        False,
        _simple(m.balanced_accuracy_score),
    ),
    Metric("precision", "Precision", B, True, False, _simple(m.precision_score, zero_division=0)),
    Metric("recall", "Recall", B, True, False, _simple(m.recall_score, zero_division=0)),
    Metric("mcc", "Matthews correlation", B, True, False, _simple(m.matthews_corrcoef)),
    Metric(
        "f1_macro",
        "F1 (macro)",
        M,
        True,
        False,
        _simple(m.f1_score, average="macro", zero_division=0),
        M,
    ),
    Metric(
        "f1_weighted",
        "F1 (weighted)",
        M,
        True,
        False,
        _simple(m.f1_score, average="weighted", zero_division=0),
    ),
    Metric("roc_auc_ovr", "ROC AUC (one-vs-rest)", M, True, True, _roc_auc_ovr),
    Metric("log_loss", "Log loss", BM, False, True, _log_loss),
    Metric("rmse", "RMSE", R, False, False, _rmse, R),
    Metric("mae", "MAE", R, False, False, _simple(m.mean_absolute_error)),
    Metric("r2", "R²", R, True, False, _simple(m.r2_score)),
    Metric("medae", "Median absolute error", R, False, False, _simple(m.median_absolute_error)),
    Metric("mape", "MAPE", R, False, False, _mape),
]
METRICS: dict[str, Metric] = {x.key: x for x in _ALL}
# Menu order per task (MENU_CARD.md §10)
ORDER = {
    "binary": [
        "roc_auc",
        "pr_auc",
        "f1",
        "accuracy",
        "balanced_accuracy",
        "precision",
        "recall",
        "mcc",
        "log_loss",
    ],
    "multiclass": [
        "f1_macro",
        "f1_weighted",
        "accuracy",
        "balanced_accuracy",
        "roc_auc_ovr",
        "log_loss",
    ],
    "regression": ["rmse", "mae", "r2", "medae", "mape"],
}


def get(key: str) -> Metric:
    try:
        return METRICS[key]
    except KeyError:
        raise KeyError(f"Unknown metric '{key}'") from None


def metrics_for(task: str) -> list[Metric]:
    return [METRICS[k] for k in ORDER[str(task)]]


def default_metric(task: str) -> str:
    return next(x.key for x in metrics_for(task) if str(task) in x.is_default_for)


def get_scores(model: Any, X: Any) -> tuple[Any, ScoreKind]:
    """Probabilities if the model has `predict_proba`, else `decision_function`, else nothing."""
    if hasattr(model, "predict_proba"):
        try:
            return model.predict_proba(X), "proba"
        except AttributeError:  # e.g. SVC(probability=False) exposes the method but not the data
            pass
    if hasattr(model, "decision_function"):
        return model.decision_function(X), "decision"
    return None, None


def compute(
    key: str, task: str, y_true: Any, y_pred: Any, y_score: Any = None, score_kind: ScoreKind = None
) -> float | None:
    metric = get(key)
    if task not in metric.task_types:
        raise ValueError(f"Metric '{key}' does not support {task}")
    if metric.needs_proba and y_score is None:
        return None
    return metric.fn(np.asarray(y_true), np.asarray(y_pred), y_score, score_kind)


def compute_all(
    task: str, y_true: Any, y_pred: Any, y_score: Any = None, score_kind: ScoreKind = None
) -> dict[str, float | None]:
    """Every metric of the task, in menu order; None where it cannot be computed."""
    return {
        x.key: compute(x.key, task, y_true, y_pred, y_score, score_kind) for x in metrics_for(task)
    }


def rank_value(key: str, value: float | None) -> float:
    """Higher is always better; unavailable metrics rank last."""
    if value is None or not np.isfinite(value):
        return float("-inf")
    return value if get(key).greater_is_better else -value
