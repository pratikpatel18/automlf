import time

import numpy as np
import pytest
from tests.plugins import make_data

from automl_forge.core import registry, tuning
from automl_forge.core.agents.preprocessor import preprocess
from automl_forge.core.agents.splitter import apply_split, split
from automl_forge.core.agents.trainer import train_algorithm
from automl_forge.core.registry.base import AlgorithmPlugin, ExplainerKind, TaskType
from automl_forge.core.schemas import PreprocessingOptions
from automl_forge.core.tuning import TuningSpec, per_algorithm_timeout, tune


class Fake(AlgorithmPlugin):
    """Score is the sampled `q` plus noise-free structure: the best trial is the one with max q."""

    key, display_name, description = "fake", "Fake", "test"
    task_types = {TaskType.BINARY}
    speed, interpretability = "fast", "high"
    needs_scaling = supports_class_weight = False
    max_train_rows = None
    explainer = ExplainerKind.KERNEL

    def build(self, task, params, seed):
        raise NotImplementedError

    def default_params(self, task):
        return {"q": 0.1}

    def search_space(self, trial, task):
        return {"q": trial.suggest_float("q", 0.0, 1.0)}


def fold_eval(delay=0.0, folds=5, fail_above=None):
    """evaluate(params, on_fold): every fold scores q (so trials are comparable and prunable)."""
    calls = []

    def evaluate(params, on_fold):
        calls.append(dict(params))
        if fail_above is not None and params["q"] > fail_above:
            raise RuntimeError("bad params")
        scores = []
        for i in range(folds):
            time.sleep(delay)
            scores.append(params["q"])
            if on_fold:
                on_fold(i, scores)
        return scores

    evaluate.calls = calls
    return evaluate


def spec(**kw):
    kw.setdefault("mode", "optuna")
    kw.setdefault("timeout_seconds", 30)
    return TuningSpec(**kw)


# --- budget formula (ARCHITECTURE.md §10) ----------------------------------------------------
def test_budget_reserves_15_percent_and_shares_it_among_parallel_trainers():
    assert per_algorithm_timeout(10, 4, 2) == pytest.approx(600 * 0.85 * 2 / 4)
    assert per_algorithm_timeout(10, 1, 2) == pytest.approx(600 * 0.85)  # one algorithm gets it all
    assert per_algorithm_timeout(60, 14, 2) == pytest.approx(3600 * 0.85 * 2 / 14)


# --- trial 0 and modes -----------------------------------------------------------------------------
def test_defaults_only_runs_exactly_one_trial_with_the_default_params():
    ev = fold_eval()
    out = tune(Fake(), "binary", "accuracy", 0, ev, TuningSpec(mode="defaults_only"))
    assert ev.calls == [{"q": 0.1}] and out.n_trials == 1 and out.stopped == "defaults_only"
    assert out.params == {"q": 0.1}


def test_trial_zero_is_the_defaults_and_always_runs_even_with_no_time_left():
    ev = fold_eval()
    out = tune(Fake(), "binary", "accuracy", 0, ev, spec(timeout_seconds=0))
    assert ev.calls == [{"q": 0.1}] and out.stopped == "timeout" and out.n_trials == 1


def test_max_trials_counts_the_default_trial():
    ev = fold_eval()
    out = tune(Fake(), "binary", "accuracy", 0, ev, spec(max_trials=6))
    assert out.n_trials == 6 and len(ev.calls) <= 6 and out.stopped == "max_trials"
    assert tune(Fake(), "binary", "accuracy", 0, fold_eval(), spec(max_trials=1)).n_trials == 1


def test_the_result_is_never_worse_than_the_defaults():
    # defaults are the best possible, so no sampled trial may replace them
    class Best(Fake):
        def default_params(self, task):
            return {"q": 1.0}

    out = tune(Best(), "binary", "accuracy", 0, fold_eval(), spec(max_trials=15))
    assert out.params == {"q": 1.0} and out.cv_scores == [1.0] * 5


def test_tuning_finds_better_params_than_the_defaults():
    out = tune(Fake(), "binary", "accuracy", 0, fold_eval(), spec(max_trials=25))
    assert out.params["q"] > 0.5 and np.mean(out.cv_scores) == pytest.approx(out.params["q"])
    assert [t["number"] for t in out.trials] == list(range(len(out.trials)))


def test_lower_is_better_metrics_are_minimised():
    out = tune(Fake(), "regression", "rmse", 0, fold_eval(), spec(max_trials=25))
    assert out.params["q"] < 0.1  # default q=0.1 is beaten by a smaller "error"


def test_same_seed_same_trials():
    a = tune(Fake(), "binary", "accuracy", 3, fold_eval(), spec(max_trials=12))
    b = tune(Fake(), "binary", "accuracy", 3, fold_eval(), spec(max_trials=12))
    assert [t["params"] for t in a.trials] == [t["params"] for t in b.trials]
    assert a.params == b.params


# --- pruning, timeout, cancel, failures ----------------------------------------------------------
def test_poor_trials_are_pruned_at_the_fold_level():
    ev = fold_eval(folds=5)
    out = tune(Fake(), "binary", "accuracy", 0, ev, spec(max_trials=30))
    assert out.n_pruned > 0
    pruned = [t for t in out.trials if t["state"] == "pruned"]
    assert all(t["params"]["q"] < out.params["q"] for t in pruned)


def test_the_timeout_is_respected_within_20_percent():
    started = time.monotonic()
    out = tune(
        Fake(),
        "binary",
        "accuracy",
        0,
        fold_eval(delay=0.05, folds=5),
        spec(timeout_seconds=1.0, max_trials=500),
    )
    elapsed = time.monotonic() - started
    assert out.stopped == "timeout" and 0.8 <= elapsed <= 1.2, elapsed
    assert out.n_trials >= 2  # trial 0 plus real tuning


def test_cancellation_stops_the_trial_in_flight_and_keeps_the_best_so_far():
    state = {"folds": 0}
    ev = fold_eval(folds=5)

    def cancel():
        state["folds"] += 1
        return state["folds"] > 12

    out = tune(Fake(), "binary", "accuracy", 0, ev, spec(should_cancel=cancel, max_trials=100))
    assert out.stopped == "cancelled" and out.n_trials < 100
    assert out.params  # the best so far survives


def test_a_failing_trial_does_not_stop_tuning_or_lose_the_defaults():
    out = tune(Fake(), "binary", "accuracy", 0, fold_eval(fail_above=0.5), spec(max_trials=20))
    assert out.n_failed > 0 and out.params["q"] <= 0.5 and out.n_trials > 1


def test_an_unscorable_metric_stops_after_trial_zero():
    def none_eval(params, on_fold):
        return [None, None, None]

    out = tune(Fake(), "binary", "log_loss", 0, none_eval, spec(max_trials=20))
    assert out.stopped == "no_score" and out.n_trials == 1


def test_progress_callback_sees_every_trial_and_the_best_so_far():
    seen = []
    tune(
        Fake(),
        "binary",
        "accuracy",
        0,
        fold_eval(),
        spec(max_trials=8, on_trial=lambda n, b: seen.append((n, b))),
    )
    assert [n for n, _ in seen][0] == 1 and seen[-1][0] == 8
    bests = [b for _, b in seen]
    assert bests == sorted(bests) and bests[-1] > 0.1  # the best never goes down


def test_live_best_goes_down_for_an_error_metric():
    errors, seen = iter([10.0, 8.0, 9.0, 3.0]), []

    def ev(params, on_fold):
        return [next(errors)] * 3

    best = lambda n, b: seen.append(b)  # noqa: E731
    out = tune(Fake(), "regression", "rmse", 0, ev, spec(max_trials=4, on_trial=best))
    assert seen == [10.0, 8.0, 8.0, 3.0] and out.cv_scores == [3.0] * 3


# --- through the Trainer, with real plugins ------------------------------------------------------------
def setup(task="binary", algo="random_forest", n=400):
    X, y, types = make_data(task, n=n, seed=2)
    import pandas as pd

    df = X.reset_index(drop=True).assign(y=pd.Series(y).reset_index(drop=True))
    sp = split(df, "y", task, seed=2, cv_folds=3)
    Xtr, Xte, ytr, yte = apply_split(df, "y", sp)
    plugin = registry.get(algo)
    prep = preprocess(
        Xtr, ytr, types, task, PreprocessingOptions(), {}, [plugin], cv_folds=3, seed=2
    )
    return plugin, prep, (Xtr, ytr, Xte, yte)


def go(plugin, prep, data, task, tuning_spec, metric):
    Xtr, ytr, Xte, yte = data
    return train_algorithm(
        plugin,
        prep.make_pipeline,
        Xtr,
        ytr,
        Xte,
        yte,
        task,
        metric=metric,
        cv_folds=3,
        seed=2,
        tuning=tuning_spec,
    )


@pytest.mark.parametrize(
    ("algo", "task", "metric"),
    [
        ("random_forest", "binary", "roc_auc"),
        ("ridge", "regression", "rmse"),
        ("decision_tree", "multiclass", "f1_macro"),
    ],
)
def test_trainer_tunes_and_is_never_worse_than_defaults_in_cv(algo, task, metric):
    plugin, prep, data = setup(task, algo)
    base = go(plugin, prep, data, task, TuningSpec(mode="defaults_only"), metric)
    tuned = go(plugin, prep, data, task, spec(max_trials=6, timeout_seconds=60), metric)
    assert (
        tuned.status == "succeeded" and tuned.n_trials == 6 and tuned.tuning_stopped == "max_trials"
    )
    better = tuned.cv_mean >= base.cv_mean if metric != "rmse" else tuned.cv_mean <= base.cv_mean
    assert better
    assert base.n_trials == 1 and base.params == plugin.default_params(TaskType(task))
    assert tuned.trials[0]["params"] == base.params
    assert tuned.test_metrics[metric] is not None


def test_a_tuned_params_set_is_what_gets_refit_and_saved():
    plugin, prep, data = setup("binary", "decision_tree")
    r = go(plugin, prep, data, "binary", spec(max_trials=8, timeout_seconds=60), "roc_auc")
    assert r.params == next(
        t["params"] for t in r.trials if t["cv_mean"] == r.cv_mean
    ) or r.params == plugin.default_params(TaskType.BINARY)


def test_tuning_none_keeps_the_phase_11_behaviour():
    plugin, prep, data = setup()
    r = go(plugin, prep, data, "binary", None, "roc_auc")
    assert r.n_trials == 1 and r.tuning_stopped is None and r.trials == []


def test_a_failure_while_tuning_is_isolated_by_the_trainer(monkeypatch):
    plugin, prep, data = setup()
    monkeypatch.setattr(tuning, "tune", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("oops")))
    from automl_forge.core.agents import trainer

    monkeypatch.setattr(trainer, "tune", tuning.tune)
    r = go(plugin, prep, data, "binary", spec(), "roc_auc")
    assert r.status == "failed" and "oops" in r.error
