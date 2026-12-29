import joblib
import numpy as np
import pandas as pd
import pytest
from tests.plugins import make_data

from automl_forge.core import metrics, registry
from automl_forge.core.agents import trainer
from automl_forge.core.agents.preprocessor import preprocess
from automl_forge.core.agents.splitter import apply_split, split
from automl_forge.core.agents.trainer import train_algorithm
from automl_forge.core.registry.base import AlgorithmPlugin, ExplainerKind, TaskType
from automl_forge.core.schemas import PreprocessingOptions

TASKS = ["binary", "multiclass", "regression"]


def setup(task="binary", n=300, seed=0, algos=("random_forest",), shuffle_target=False, **options):
    X, y, types = make_data(task, n=n, seed=seed)
    y = pd.Series(y).reset_index(drop=True)
    if shuffle_target:
        y = pd.Series(np.random.default_rng(seed).permutation(y.to_numpy()))
    df = X.reset_index(drop=True).assign(y=y)
    sp = split(df, "y", task, seed=seed, cv_folds=3)
    Xtr, Xte, ytr, yte = apply_split(df, "y", sp)
    plugins = [registry.get(a) for a in algos]
    prep = preprocess(
        Xtr, ytr, types, task, PreprocessingOptions(**options), {}, plugins, cv_folds=3, seed=seed
    )
    return plugins, prep, (Xtr, ytr, Xte, yte)


def run(plugin, prep, data, task, metric=None, **kw):
    Xtr, ytr, Xte, yte = data
    return train_algorithm(
        plugin, prep.make_pipeline, Xtr, ytr, Xte, yte, task,
        metric=metric or metrics.default_metric(task), cv_folds=3, seed=0, **kw,
    )  # fmt: skip


PAIRS = [(p.key, str(t)) for p in registry.all_plugins() for t in sorted(p.task_types)]


@pytest.mark.parametrize(("key", "task"), PAIRS)
def test_every_plugin_trains_and_evaluates_through_the_same_path(key, task, tmp_path):
    plugins, prep, data = setup(task, algos=(key,))
    r = run(plugins[0], prep, data, task, out_dir=tmp_path)
    assert r.status == "succeeded", r.error
    assert len(r.cv_scores) == 3 and r.cv_mean is not None and r.cv_std is not None
    assert set(r.test_metrics) == {m.key for m in metrics.metrics_for(task)}
    assert r.test_metrics[metrics.default_metric(task)] is not None
    assert r.fit_seconds > 0 and r.latency_ms_per_1000 > 0 and r.size_bytes > 0
    assert r.params == plugins[0].default_params(TaskType(task))
    model = joblib.load(r.model_path)  # a saved pipeline predicts on raw feature columns
    assert len(model.predict(data[2])) == len(data[2])
    assert (r.classes is None) == (task == "regression")


def test_the_scores_are_sensible_for_a_learnable_target():
    plugins, prep, data = setup("binary", n=600, algos=("logistic_regression",))
    r = run(plugins[0], prep, data, "binary")
    assert r.test_metrics["roc_auc"] > 0.7 and abs(r.cv_mean - r.test_metrics["roc_auc"]) < 0.15
    plugins, prep, data = setup("regression", n=600, algos=("ridge",))
    assert run(plugins[0], prep, data, "regression").test_metrics["r2"] > 0.5


def test_same_seed_gives_the_same_results():
    plugins, prep, data = setup("binary", algos=("random_forest",))
    a, b = (run(plugins[0], prep, data, "binary") for _ in range(2))
    assert a.cv_scores == b.cv_scores and a.test_metrics == b.test_metrics


def test_a_failing_plugin_returns_a_failed_result_instead_of_raising():
    class Boom(AlgorithmPlugin):
        key, display_name, description = "boom", "Boom", "always fails"
        task_types = {TaskType.BINARY}
        speed, interpretability = "fast", "high"
        needs_scaling = supports_class_weight = False
        max_train_rows = None
        explainer = ExplainerKind.KERNEL

        def build(self, task, params, seed):
            raise RuntimeError("kaboom")

        def default_params(self, task):
            return {}

        def search_space(self, trial, task):
            return {}

    plugins, prep, data = setup("binary")
    r = run(Boom(), prep, data, "binary")
    assert r.status == "failed" and "kaboom" in r.error and r.model_path is None
    assert run(plugins[0], prep, data, "binary").status == "succeeded"  # the next one still runs


def test_a_failure_inside_a_cv_fold_is_isolated_too(monkeypatch):
    plugins, prep, data = setup("binary")
    calls = []

    def flaky(*a, **k):
        calls.append(1)
        raise ValueError("fold exploded")

    monkeypatch.setattr(trainer, "_predict_scores", flaky)
    r = run(plugins[0], prep, data, "binary")
    assert r.status == "failed" and "fold exploded" in r.error and calls


def test_max_train_rows_samples_stratified_and_records_it(monkeypatch):
    monkeypatch.setattr(type(registry.get("svm")), "max_train_rows", 120)
    plugins, prep, data = setup("binary", n=600, algos=("svm", "random_forest"))
    svm, rf = (run(p, prep, data, "binary") for p in plugins)
    assert svm.status == "succeeded" and svm.sampled_rows == 120
    assert rf.sampled_rows is None
    X, y = data[0], data[1].to_numpy()
    Xs, ys, n = trainer.sample_train(X, y, "binary", 120, 0)
    assert n == 120 and len(Xs) == len(ys) == 120
    assert abs(np.mean(ys == ys[0]) - np.mean(y == ys[0])) < 0.05  # class balance kept
    assert trainer.sample_train(X, y, "binary", 10_000, 0)[2] is None


def test_labels_are_encoded_and_the_mapping_is_kept(tmp_path):
    X, y, types = make_data("multiclass", n=400, seed=1)
    df = X.reset_index(drop=True).assign(y=y.to_numpy())
    sp = split(df, "y", "multiclass", seed=1, cv_folds=3)
    Xtr, Xte, ytr, yte = apply_split(df, "y", sp)
    plugins = [registry.get("xgboost")]  # XGBoost rejects string labels
    prep = preprocess(
        Xtr, ytr, types, "multiclass", PreprocessingOptions(), {}, plugins, cv_folds=3
    )
    r = run(plugins[0], prep, (Xtr, ytr, Xte, yte), "multiclass", out_dir=tmp_path)
    assert r.status == "succeeded", r.error
    assert r.classes == ["hi", "lo", "mid"]
    assert set(joblib.load(r.model_path).predict(Xte)) <= {0, 1, 2}


def test_models_without_probabilities_still_score_by_decision_function(tmp_path):
    plugins, prep, data = setup("binary", n=400, algos=("svm",))
    r = run(plugins[0], prep, data, "binary", out_dir=tmp_path)
    assert r.test_metrics["roc_auc"] > 0.6 and r.test_metrics["log_loss"] is None
    assert r.cv_mean is not None


def test_a_metric_the_model_cannot_produce_gives_no_cv_score_not_a_crash():
    plugins, prep, data = setup("binary", n=400, algos=("svm",))
    r = run(plugins[0], prep, data, "binary", metric="log_loss")
    assert r.status == "succeeded" and r.cv_mean is None and r.cv_scores == [None] * 3


def test_cross_validation_never_fits_on_a_validation_fold():
    from sklearn.base import BaseEstimator, ClassifierMixin

    seen: list[set[int]] = []

    class Spy(ClassifierMixin, BaseEstimator):
        def fit(self, X, y):
            seen.append(set(X.index))
            self.classes_ = np.unique(y)
            return self

        def predict(self, X):
            return np.zeros(len(X), dtype=int)

    X = pd.DataFrame({"a": np.arange(90.0)})
    y = np.tile([0, 1, 0], 30)
    trainer.cross_validate(Spy(), X, y, "binary", "accuracy", 3, 0)
    assert len(seen) == 3
    assert all(len(s) == 60 for s in seen)
    assert len(set.intersection(*seen)) < 60  # folds differ, so each leaves different rows out
    assert set.union(*seen) == set(range(90))


def test_regression_target_is_not_label_encoded():
    plugins, prep, data = setup("regression", algos=("ridge",))
    r = run(plugins[0], prep, data, "regression")
    assert r.classes is None and r.cv_mean > 0
