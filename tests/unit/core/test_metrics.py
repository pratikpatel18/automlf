import re
from pathlib import Path

import numpy as np
import pytest
from sklearn import metrics as sk
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC

from automl_forge.core import metrics
from automl_forge.core.planning import PlanValidationError, check_selection, validate_selection

rng = np.random.default_rng(0)
DOC = (Path(__file__).resolve().parents[3] / "docs" / "MENU_CARD.md").read_text(encoding="utf-8")


def binary(n=300):
    y = rng.integers(0, 2, n)
    p = np.clip(0.5 + (y - 0.5) * 0.6 + rng.normal(0, 0.25, n), 0.01, 0.99)
    return y, (p > 0.5).astype(int), np.c_[1 - p, p]


def multi(n=400, k=3):
    y = rng.integers(0, k, n)
    raw = rng.random((n, k)) + 2.0 * np.eye(k)[y]
    proba = raw / raw.sum(1, keepdims=True)
    return y, proba.argmax(1), proba


# --- correctness against sklearn ------------------------------------------------------------------
def test_binary_metrics_match_sklearn():
    y, pred, proba = binary()
    got = metrics.compute_all("binary", y, pred, proba, "proba")
    assert got["roc_auc"] == pytest.approx(sk.roc_auc_score(y, proba[:, 1]))
    assert got["pr_auc"] == pytest.approx(sk.average_precision_score(y, proba[:, 1]))
    assert got["f1"] == pytest.approx(sk.f1_score(y, pred))
    assert got["accuracy"] == pytest.approx(sk.accuracy_score(y, pred))
    assert got["balanced_accuracy"] == pytest.approx(sk.balanced_accuracy_score(y, pred))
    assert got["precision"] == pytest.approx(sk.precision_score(y, pred))
    assert got["recall"] == pytest.approx(sk.recall_score(y, pred))
    assert got["mcc"] == pytest.approx(sk.matthews_corrcoef(y, pred))
    assert got["log_loss"] == pytest.approx(sk.log_loss(y, proba))


def test_multiclass_metrics_match_sklearn():
    y, pred, proba = multi()
    got = metrics.compute_all("multiclass", y, pred, proba, "proba")
    assert got["f1_macro"] == pytest.approx(sk.f1_score(y, pred, average="macro"))
    assert got["f1_weighted"] == pytest.approx(sk.f1_score(y, pred, average="weighted"))
    assert got["roc_auc_ovr"] == pytest.approx(sk.roc_auc_score(y, proba, multi_class="ovr"))
    assert got["log_loss"] == pytest.approx(sk.log_loss(y, proba))
    assert got["accuracy"] == pytest.approx(sk.accuracy_score(y, pred))


def test_regression_metrics_match_sklearn():
    y = rng.uniform(1, 10, 200)
    pred = y + rng.normal(0, 1, 200)
    got = metrics.compute_all("regression", y, pred)
    assert got["rmse"] == pytest.approx(np.sqrt(sk.mean_squared_error(y, pred)))
    assert got["mae"] == pytest.approx(sk.mean_absolute_error(y, pred))
    assert got["r2"] == pytest.approx(sk.r2_score(y, pred))
    assert got["medae"] == pytest.approx(sk.median_absolute_error(y, pred))
    assert got["mape"] == pytest.approx(sk.mean_absolute_percentage_error(y, pred))


def test_a_class_missing_from_the_test_split_does_not_break_auc_or_log_loss():
    y = np.array([0, 0, 1, 1, 0, 1])  # class 2 exists in the model but not in y
    proba = np.array(
        [
            [0.7, 0.2, 0.1],
            [0.6, 0.3, 0.1],
            [0.2, 0.7, 0.1],
            [0.1, 0.8, 0.1],
            [0.5, 0.4, 0.1],
            [0.3, 0.6, 0.1],
        ]
    )
    assert metrics.compute("log_loss", "multiclass", y, proba.argmax(1), proba, "proba") is not None


# --- direction, defaults, menu --------------------------------------------------------------------------
def test_directions_defaults_and_order_follow_the_menu_card():
    assert metrics.default_metric("binary") == "roc_auc"
    assert metrics.default_metric("multiclass") == "f1_macro"
    assert metrics.default_metric("regression") == "rmse"
    lower = {k for k, x in metrics.METRICS.items() if not x.greater_is_better}
    assert lower == {"log_loss", "rmse", "mae", "medae", "mape"}
    section = DOC.split("## 10. Section G")[1].split("## 11.")[0]
    for task, keys in metrics.ORDER.items():
        row = next(line for line in section.splitlines() if line.startswith(f"| {task} |"))
        assert re.findall(r"`(\w+)`", row.split("|")[2]) == keys, task
    assert [x.key for x in metrics.metrics_for("regression")] == [
        "rmse",
        "mae",
        "r2",
        "medae",
        "mape",
    ]


def test_rank_value_orients_every_metric_the_same_way():
    assert metrics.rank_value("roc_auc", 0.9) > metrics.rank_value("roc_auc", 0.8)
    assert metrics.rank_value("rmse", 1.0) > metrics.rank_value("rmse", 2.0)
    assert metrics.rank_value("rmse", None) == float("-inf") < metrics.rank_value("rmse", 1e9)


# --- models without predict_proba ---------------------------------------------------------------------------
def test_models_without_predict_proba_use_decision_function_for_auc():
    X = rng.normal(size=(200, 4))
    y = (X[:, 0] > 0).astype(int)
    svc = SVC().fit(X, y)  # probability=False
    scores, kind = metrics.get_scores(svc, X)
    assert kind == "decision" and scores.ndim == 1
    got = metrics.compute_all("binary", y, svc.predict(X), scores, kind)
    assert got["roc_auc"] == pytest.approx(sk.roc_auc_score(y, svc.decision_function(X)))
    assert got["log_loss"] is None  # decision values are not probabilities
    assert got["f1"] is not None
    _, kind = metrics.get_scores(LogisticRegression().fit(X, y), X)
    assert kind == "proba"


def test_multiclass_auc_from_decision_values_is_computed_via_softmax():
    X = rng.normal(size=(300, 4))
    y = np.digitize(X[:, 0], [-0.5, 0.5])
    svc = SVC(decision_function_shape="ovr").fit(X, y)
    scores, kind = metrics.get_scores(svc, X)
    assert metrics.compute("roc_auc_ovr", "multiclass", y, svc.predict(X), scores, kind) > 0.8


def test_unavailable_inputs_give_none_not_errors():
    y, pred, _ = binary()
    assert metrics.compute("roc_auc", "binary", y, pred, None, None) is None
    assert metrics.compute("mape", "regression", [0.0, 1.0], [0.1, 1.1]) is None
    with pytest.raises(ValueError, match="does not support"):
        metrics.compute("rmse", "binary", y, pred)
    with pytest.raises(KeyError):
        metrics.get("vibes")


# --- V-04 / V-05 ----------------------------------------------------------------------------------------------------
def rules(algorithms, metric, task, **stats):
    return [(e["rule"]) for e in validate_selection(algorithms, metric, task, stats)]


def test_v04_algorithm_selection():
    assert rules(["logistic_regression", "random_forest"], "roc_auc", "binary") == []
    assert rules([], "roc_auc", "binary") == ["V-04"]
    assert rules(["ghost"], "roc_auc", "binary") == ["V-04"]
    assert rules(["ridge"], "roc_auc", "binary") == ["V-04"]  # regression-only
    assert rules(["naive_bayes"], "rmse", "regression") == ["V-04"]
    assert rules(["naive_bayes"], "roc_auc", "regression") == ["V-04", "V-05"]
    assert rules(["random_forest", "random_forest"], "roc_auc", "binary") == ["V-04"]


def test_v05_metric_selection():
    assert rules(["ridge"], "rmse", "regression") == []
    assert rules(["ridge"], "roc_auc", "regression") == ["V-05"]
    assert rules(["random_forest"], "nonsense", "binary") == ["V-05"]
    assert rules(["ridge"], "mape", "regression", target_has_zero=True) == ["V-05"]
    assert rules(["ridge"], "mape", "regression", target_has_zero=False) == []


def test_check_selection_raises_with_rule_ids():
    with pytest.raises(PlanValidationError) as e:
        check_selection([], "bad", "binary", {})
    assert {x["rule"] for x in e.value.errors} == {"V-04", "V-05"}


def test_training_stats_flags_zero_targets():
    import pandas as pd

    from automl_forge.core.agents.preprocessor import training_stats

    X = pd.DataFrame({"a": [1.0, 2.0, 3.0]})
    assert training_stats(X, pd.Series([0.0, 1.0, 2.0]), {"a": "numeric"}, "regression")[
        "target_has_zero"
    ]
    assert not training_stats(X, pd.Series([1.0, 2.0, 3.0]), {"a": "numeric"}, "regression")[
        "target_has_zero"
    ]
