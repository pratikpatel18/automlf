import json

import joblib
import numpy as np
import pandas as pd
import pytest
from tests.unit.core.test_trainer import run, setup

from automl_forge.core.agents import explainer
from automl_forge.core.agents.explainer import _inner, _transform, explain
from automl_forge.core.schemas import ExplainabilityOptions

ALGOS = ("random_forest", "logistic_regression", "knn")  # TREE, LINEAR, KERNEL


@pytest.fixture(autouse=True)
def small_kernel(monkeypatch):  # KernelExplainer is slow: shrink it, the code path is the same
    monkeypatch.setattr(explainer, "KERNEL_BACKGROUND", 10)
    monkeypatch.setattr(explainer, "KERNEL_ROWS", 15)


@pytest.fixture(scope="module")
def trained(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("m")
    plugins, prep, data = setup("binary", algos=ALGOS)
    results = [run(p, prep, data, "binary", out_dir=tmp) for p in plugins]
    return results, data


def go(trained, tmp_path, order=ALGOS, task="binary", **opts):
    results, (_, _, Xte, yte) = trained
    return explain(list(order), results, Xte, yte, task, ExplainabilityOptions(**opts), tmp_path)


@pytest.mark.parametrize(
    ("algo", "method"),
    [
        ("random_forest", "shap_tree"),
        ("logistic_regression", "shap_linear"),
        ("knn", "shap_kernel"),
    ],
)
def test_each_explainer_kind_runs_and_writes_its_outputs(trained, tmp_path, algo, method):
    out = go(trained, tmp_path, order=[algo])
    (ex,) = out.explanations
    assert (ex.algorithm, ex.method, ex.feature_space) == (algo, method, "transformed")
    folder = tmp_path / algo
    assert (folder / "shap_values.npz").exists()
    top = json.loads((folder / "top_features.json").read_text())["top_features"]
    assert [t["rank"] for t in top] == list(range(1, len(top) + 1))
    assert all(a["mean_abs_shap"] >= b["mean_abs_shap"] for a, b in zip(top, top[1:], strict=False))
    assert {"global_bar", "beeswarm"} <= {p.stem for p in (folder / "plots").glob("*.png")}


def test_a_model_trained_with_smote_gets_shap_too(tmp_path):
    """The resampler sits in the pipeline before the model, but acts in training only."""
    plugins, prep, data = setup("binary", algos=("xgboost",), imbalance="smote")
    results = [run(plugins[0], prep, data, "binary", out_dir=tmp_path / "models")]
    (ex,) = go((results, data), tmp_path, order=["xgboost"]).explanations
    assert ex.method == "shap_tree"


def test_feature_names_match_the_pipeline(trained, tmp_path):
    results, (_, _, Xte, _) = trained
    r = next(r for r in results if r.algorithm == "random_forest")
    pipe = _inner(joblib.load(r.model_path))
    _, names = _transform(pipe, Xte)
    assert names == [str(n) for n in pipe[:-1].get_feature_names_out()]
    out = go(trained, tmp_path, order=["random_forest"])
    assert {t["feature"] for t in out.explanations[0].top_features} <= set(names)


def test_scope_best_explains_one_model_and_top3_explains_three(trained, tmp_path):
    assert [e.algorithm for e in go(trained, tmp_path / "a", scope="best").explanations] == [
        "random_forest"
    ]
    assert len(go(trained, tmp_path / "b", scope="top3").explanations) == 3


def test_local_samples_controls_the_number_of_waterfall_plots(trained, tmp_path):
    for n in (0, 3):
        go(trained, tmp_path / str(n), order=["logistic_regression"], local_samples=n)
        local = list((tmp_path / str(n) / "logistic_regression" / "plots").glob("local_*.json"))
        assert len(local) == n


def test_disabled_and_empty_runs_are_skipped(trained, tmp_path):
    assert go(trained, tmp_path, enabled=False).status == "skipped"
    assert not any(tmp_path.iterdir())
    none = explain([], [], None, [], "binary", ExplainabilityOptions(), tmp_path)
    assert none.status == "skipped" and none.reason == "no model succeeded"


def test_a_timeout_falls_back_to_permutation_with_an_audit_entry(trained, tmp_path, monkeypatch):
    def slow(*a, **k):
        import time

        time.sleep(5)

    monkeypatch.setattr(explainer, "_explain_shap", slow)
    results, (_, _, Xte, yte) = trained
    out = explain(["random_forest"], results, Xte, yte, "binary", ExplainabilityOptions(),
                  tmp_path, timeout_seconds=0.2)  # fmt: skip
    (ex,) = out.explanations
    assert (ex.method, ex.feature_space) == ("permutation", "original")
    assert {t["feature"] for t in ex.top_features} <= set(Xte.columns)
    (a,) = out.audit
    assert (a.stage, a.action, a.decided_by) == ("explain", "permutation_fallback", "system")
    assert "TimeoutError" in a.reason


def test_a_shap_error_also_falls_back(trained, tmp_path, monkeypatch):
    def boom(*a, **k):
        raise RuntimeError("unsupported model")

    monkeypatch.setattr(explainer, "_explain_shap", boom)
    out = go(trained, tmp_path, order=["logistic_regression"])
    assert out.explanations[0].method == "permutation" and "RuntimeError" in out.audit[0].reason


@pytest.mark.parametrize("task", ["multiclass", "regression"])
def test_multiclass_and_regression_are_explained(task, tmp_path):
    plugins, prep, data = setup(task, algos=("random_forest",))
    r = run(plugins[0], prep, data, task, out_dir=tmp_path / "m")
    _, _, Xte, yte = data
    out = explain(["random_forest"], [r], Xte, yte, task, ExplainabilityOptions(), tmp_path / "e")
    assert out.explanations[0].method == "shap_tree" and out.explanations[0].top_features
    assert not np.isnan([t["mean_abs_shap"] for t in out.explanations[0].top_features]).any()


def test_pca_pipelines_warn_that_features_are_components(tmp_path):
    from sklearn.decomposition import PCA
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import Pipeline

    from automl_forge.core.registry.base import ExplainerKind

    rng = np.random.default_rng(0)
    X = pd.DataFrame(rng.normal(size=(120, 5)), columns=list("abcde"))
    y = (X["a"] + rng.normal(size=120) > 0).astype(int)
    model = Pipeline([("pca", PCA(3)), ("model", LogisticRegression())]).fit(X, y)
    ex = explainer._explain_shap(ExplainerKind.LINEAR, model, X, "binary", 0, 0, tmp_path)
    assert any(w.startswith("W-02") for w in ex.warnings)
    assert len(ex.top_features) == 3
