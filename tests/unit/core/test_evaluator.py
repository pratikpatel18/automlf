import json

import numpy as np
import pytest
from tests.unit.core.test_trainer import run, setup

from automl_forge.core.agents.evaluator import evaluate, save_leaderboard, save_model_plots
from automl_forge.core.agents.trainer import ModelResult


def res(key, cv, test, std=0.01, ms=10.0, metric="roc_auc", status="succeeded"):
    return ModelResult(key, status, cv_mean=cv, cv_std=std, latency_ms_per_1000=ms,
                       test_metrics={metric: test}, error=None if status == "succeeded" else "boom")  # fmt: skip


Y = np.array(["a", "b"] * 50)


def keys(ev):
    return [i["algorithm_key"] for i in ev.items]


def test_higher_is_better_ranks_descending_and_puts_no_cv_score_last():
    ev = evaluate([res("a", 0.70, 0.7), res("b", 0.90, 0.9), res("c", None, 0.99)], Y, Y, "binary", "roc_auc")  # fmt: skip
    assert keys(ev) == ["b", "a", "c"] and [i["rank"] for i in ev.items] == [1, 2, 3]
    assert ev.best == "b" and ev.greater_is_better


def test_lower_is_better_ranks_ascending():
    y = np.arange(100.0)
    ev = evaluate([res("a", 5.0, 5, metric="rmse"), res("b", 2.0, 2, metric="rmse")], y, y, "regression", "rmse")  # fmt: skip
    assert keys(ev) == ["b", "a"] and not ev.greater_is_better


def test_ties_go_to_lower_cv_std_then_faster_inference():
    ev = evaluate([res("slow", 0.8, 0.8, 0.02, 5), res("steady", 0.8, 0.8, 0.01, 50),
                   res("fast", 0.8, 0.8, 0.01, 5)], Y, Y, "binary", "roc_auc")  # fmt: skip
    assert keys(ev) == ["fast", "steady", "slow"]


def test_failed_models_are_listed_not_ranked():
    ev = evaluate([res("a", 0.8, 0.8), res("x", None, None, status="failed")], Y, Y, "binary", "roc_auc")  # fmt: skip
    assert keys(ev) == ["a"] and ev.failed == [{"algorithm_key": "x", "error": "boom"}]


def test_baseline_is_the_prior_and_is_not_ranked():
    ev = evaluate([res("a", 0.8, 0.8)], Y, Y, "binary", "roc_auc")
    assert ev.baseline["algorithm_key"] == "dummy" and ev.baseline["test_score"] == pytest.approx(0.5)  # fmt: skip
    assert "dummy" not in keys(ev)
    reg = evaluate([res("a", 1, 1, metric="rmse")], np.arange(100.0), np.arange(100.0), "regression", "rmse")  # fmt: skip
    assert reg.baseline["test_score"] == pytest.approx(np.arange(100.0).std())


def codes(ev):
    return [w["code"] for w in ev.warnings]


def test_overfit_gap_warning_uses_the_absolute_gap_for_bounded_metrics():
    assert "overfit_gap" in codes(evaluate([res("a", 0.95, 0.80)], Y, Y, "binary", "roc_auc"))
    assert "overfit_gap" not in codes(evaluate([res("a", 0.85, 0.80)], Y, Y, "binary", "roc_auc"))


def test_overfit_gap_is_relative_for_unbounded_metrics():
    y = np.arange(100.0)
    big = evaluate([res("a", 30000.0, 31000.0, metric="rmse")], y, y, "regression", "rmse")
    assert "overfit_gap" not in codes(big)  # 3 %, though the absolute gap is 1000
    off = evaluate([res("a", 30000.0, 40000.0, metric="rmse")], y, y, "regression", "rmse")
    assert "overfit_gap" in codes(off)


def test_weak_signal_warning_both_directions():
    assert "weak_signal" in codes(evaluate([res("a", 0.5, 0.51)], Y, Y, "binary", "roc_auc"))
    assert "weak_signal" not in codes(evaluate([res("a", 0.8, 0.8)], Y, Y, "binary", "roc_auc"))
    y = np.arange(100.0)  # baseline RMSE = y.std() ~ 28.9
    assert "weak_signal" in codes(evaluate([res("a", 28.8, 28.8, metric="rmse")], y, y, "regression", "rmse"))  # fmt: skip
    assert "weak_signal" not in codes(evaluate([res("a", 5.0, 5.0, metric="rmse")], y, y, "regression", "rmse"))  # fmt: skip


def test_leaderboard_csv_has_ranked_rows_then_the_baseline(tmp_path):
    ev = evaluate([res("a", 0.7, 0.7), res("b", 0.9, 0.9)], Y, Y, "binary", "roc_auc")
    lines = save_leaderboard(ev, tmp_path).read_text().splitlines()
    assert lines[0].startswith("rank,algorithm,cv_mean")
    assert [ln.split(",")[:2] for ln in lines[1:]] == [["1", "b"], ["2", "a"], ["", "dummy"]]
    assert json.loads((tmp_path / "leaderboard.json").read_text())["best"] == "b"


@pytest.mark.parametrize("task", ["binary", "multiclass", "regression"])
def test_real_models_get_a_leaderboard_and_valid_plots_for_every_task(task, tmp_path):
    plugins, prep, data = setup(task, algos=("random_forest",))
    Xtr, ytr, Xte, yte = data
    r = run(plugins[0], prep, data, task, out_dir=tmp_path / "m")
    from automl_forge.core import metrics

    ev = evaluate([r], ytr, yte, task, metrics.default_metric(task))
    assert ev.best == "random_forest"
    written = save_model_plots([r], Xte, yte, task, tmp_path / "plots")["random_forest"]
    names = {p.stem for p in written}
    want = {"regression": {"predicted_vs_actual", "residual_hist", "residuals_vs_predicted"}}.get(
        task, {"confusion_matrix", "roc", "pr", "calibration"}
    )
    assert want <= names
    for p in written:
        assert p.stat().st_size > 0
        if p.suffix == ".json":
            assert "data" in json.loads(p.read_text())
        else:
            assert p.read_bytes()[:4] == b"\x89PNG"


def test_a_plot_failure_is_skipped_not_raised(tmp_path):
    bad = ModelResult("x", "succeeded", model_path=str(tmp_path / "missing.joblib"), classes=["a"])
    assert save_model_plots([bad], None, Y, "binary", tmp_path) == {}
