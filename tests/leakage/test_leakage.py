"""Data-leakage guarantees (TESTING.md §5.4, tests 1-5). Blocking in CI: `pytest -m leakage`."""

import numpy as np
import pandas as pd
import pytest
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict, cross_val_score
from tests.plugins import LINEAR, TREE, estimator_for, make_data

from automl_forge.core.agents.preprocessor import preprocess
from automl_forge.core.agents.splitter import apply_split, split
from automl_forge.core.schemas import PreprocessingOptions

pytestmark = pytest.mark.leakage

SENTINEL = 1e9


def prep(X, y, types, options=None, plugin=LINEAR, task="binary"):
    return preprocess(X, y, types, task, options or PreprocessingOptions(), {}, [plugin], seed=1)


# 1 ---------------------------------------------------------------------------------------------------
def test_sentinel_in_test_rows_never_reaches_fitted_statistics():
    X, y, types = make_data("binary", n=800, seed=3)
    df = X.assign(y=y)
    plain = split(df, "y", "binary", seed=5)
    poisoned = df.copy()
    numeric = ["num", "skewed", "outl"]
    poisoned.loc[plain.test_idx, numeric] = SENTINEL

    sp = split(poisoned, "y", "binary", seed=5)
    assert sp.train_idx == plain.train_idx  # the split itself ignores feature values
    assert poisoned[numeric].mean().min() > 1e6  # the poison is strong enough to show up

    results = {}
    for name, frame in (("plain", df), ("poisoned", poisoned)):
        Xtr, _, ytr, _ = apply_split(frame, "y", split(frame, "y", "binary", seed=5))
        res = prep(Xtr, ytr, types, PreprocessingOptions(outliers="iqr_cap", scaling="standard"))
        pipe = res.make_pipeline(LINEAR, estimator_for(LINEAR, "binary")).fit(Xtr, ytr)
        branch = pipe.named_steps["preprocess"].named_transformers_
        results[name] = (res.plan.to_dict(), res.stats, branch)
    assert results["plain"][0] == results["poisoned"][0]  # same decisions
    assert results["plain"][1] == results["poisoned"][1]  # same statistics
    for key, branch in results["poisoned"][2].items():
        if not key.startswith("num_"):
            continue
        ref = results["plain"][2][key]
        assert np.allclose(
            branch.named_steps["impute"].statistics_, ref.named_steps["impute"].statistics_
        )
        assert np.allclose(branch.named_steps["scale"].mean_, ref.named_steps["scale"].mean_)
        assert np.all(branch.named_steps["scale"].mean_ < 1e6)
        if "cap" in branch.named_steps:
            assert np.all(branch.named_steps["cap"].upper_ < 1e6)


# 2 ---------------------------------------------------------------------------------------------------
class SpyTransformer(BaseEstimator, TransformerMixin):
    """Pass-through that records which rows `fit` saw."""

    seen: list[set] = []

    def fit(self, X, y=None):
        SpyTransformer.seen.append(set(X.index))
        return self

    def transform(self, X):
        return X


def test_cross_validation_fits_every_step_on_the_training_fold_only():
    X, y, types = make_data("binary", n=500, seed=2)
    pipe = prep(X, y, types).make_pipeline(LINEAR, estimator_for(LINEAR, "binary"))
    pipe.steps.insert(0, ("spy", SpyTransformer()))
    SpyTransformer.seen = []
    cv = StratifiedKFold(5, shuffle=True, random_state=0)
    cross_val_score(pipe, X, y, cv=cv)
    folds = list(cv.split(X, y))
    assert len(SpyTransformer.seen) == len(folds) == 5
    for fitted_on, (train, val) in zip(SpyTransformer.seen, folds, strict=True):
        assert fitted_on == set(X.index[train])
        assert not fitted_on & set(X.index[val])


# 3 ---------------------------------------------------------------------------------------------------
class CountingLR(LogisticRegression):
    """Records how many rows (and of which classes) the model was fitted on."""

    fits: list[dict] = []

    def fit(self, X, y, sample_weight=None):
        CountingLR.fits.append({"n": len(y), "classes": pd.Series(y).value_counts().to_dict()})
        return super().fit(X, y, sample_weight)


@pytest.mark.parametrize("method", ["undersample", "smote"])
def test_resampling_happens_inside_training_folds_only(method):
    X, y, types = make_data("binary", n=600, seed=4)
    y = pd.Series(np.where(np.arange(600) % 8 == 0, "yes", "no"), index=X.index)  # 12.5% minority
    res = prep(X, y, types, PreprocessingOptions(imbalance=method))
    pipe = res.make_pipeline(LINEAR, CountingLR(max_iter=300))
    CountingLR.fits = []
    cv = StratifiedKFold(5, shuffle=True, random_state=0)
    preds = cross_val_predict(pipe, X, y, cv=cv)
    assert len(preds) == len(X)  # every validation row predicted once, none added or removed
    for fit, (train, _) in zip(CountingLR.fits, cv.split(X, y), strict=True):
        counts = y.iloc[train].value_counts()
        expected = 2 * counts.min() if method == "undersample" else 2 * counts.max()
        assert fit["n"] == expected, (method, fit, counts.to_dict())
        assert len(set(fit["classes"].values())) == 1  # balanced after resampling
    # predicting never resamples
    fitted = pipe.fit(X, y)
    assert len(fitted.predict(X.head(37))) == 37


# 4 ---------------------------------------------------------------------------------------------------
def test_target_encoding_is_cross_fitted_during_fit():
    n = 400
    X, y, types = make_data("binary", n=n, seed=6)
    X["uid"] = [f"u{i}" for i in range(n)]  # every row has its own level
    types["uid"] = "categorical"
    res = prep(X, y, types, PreprocessingOptions(encoding="target"))
    pipe = res.make_pipeline(LINEAR, estimator_for(LINEAR, "binary"))
    y_num = (y == "yes").astype(float).to_numpy()
    front = pipe[:-1]
    col = list(front.fit(X, y).get_feature_names_out()).index("uid")
    fit_time = front.fit_transform(X, y)[:, col]  # what the model sees while training
    predict_time = front.transform(X)[:, col]  # what a naive, in-sample encoder would give
    assert abs(np.corrcoef(predict_time, y_num)[0, 1]) > 0.9  # the leak exists if not cross-fitted
    with np.errstate(invalid="ignore"):  # a constant column has no correlation: nothing leaked
        leak = np.nan_to_num(np.corrcoef(fit_time, y_num)[0, 1])
    assert abs(leak) < 0.3  # ...and fitting avoids it


# 5 ---------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("task", ["binary", "regression"])
def test_target_plus_noise_is_detected_on_train_and_dropped(task):
    X, y, types = make_data(task, n=500, seed=8)
    y_num = (y == "yes").astype(float) if task == "binary" else y
    df = X.assign(y=y, leak=y_num + np.random.default_rng(0).normal(0, 0.001, len(y)))
    sp = split(df, "y", task, seed=1, leakage_action="drop")
    assert sp.dropped == ["leak"]
    Xtr, Xte, _, _ = apply_split(df, "y", sp)
    assert "leak" not in Xtr.columns and "leak" not in Xte.columns
    entry = next(a for a in sp.audit if a.action == "drop_column")
    assert entry.column == "leak" and entry.decided_by == "user" and entry.stage == "split"


def test_honest_pipeline_is_not_suspiciously_good():
    """Guard against the whole chain leaking: random labels must score about chance."""
    X, y, types = make_data("binary", n=600, seed=9)
    y = pd.Series(np.random.default_rng(0).choice(["yes", "no"], len(y)), index=X.index)
    pipe = prep(X, y, types, PreprocessingOptions(encoding="target"), plugin=TREE).make_pipeline(
        TREE, estimator_for(TREE, "binary")
    )
    score = cross_val_score(
        pipe, X, y, cv=StratifiedKFold(5, shuffle=True, random_state=0), scoring="roc_auc"
    ).mean()
    assert 0.4 < score < 0.6


# 6 ---------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("algorithm", ["logistic_regression", "random_forest", "lightgbm"])
def test_shuffled_labels_cannot_beat_chance(algorithm):
    """If anything in the train/CV path leaked the target, a shuffled target would still score."""
    from automl_forge.core import registry
    from automl_forge.core.agents.trainer import train_algorithm

    X, y, types = make_data("binary", n=600, seed=11)
    y = pd.Series(np.random.default_rng(0).permutation(y.to_numpy())).reset_index(drop=True)
    df = X.reset_index(drop=True).assign(y=y)
    sp = split(df, "y", "binary", seed=2, cv_folds=5)
    Xtr, Xte, ytr, yte = apply_split(df, "y", sp)
    plugin = registry.get(algorithm)
    res = preprocess(Xtr, ytr, types, "binary", PreprocessingOptions(), {}, [plugin], seed=2)
    r = train_algorithm(
        plugin, res.make_pipeline, Xtr, ytr, Xte, yte, "binary", metric="roc_auc", seed=2
    )
    assert r.status == "succeeded", r.error
    assert 0.4 <= r.cv_mean <= 0.6, r.cv_scores
