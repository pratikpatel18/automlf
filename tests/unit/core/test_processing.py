import os
import subprocess
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.compose import TransformedTargetRegressor
from sklearn.pipeline import Pipeline
from tests.plugins import ALL, LINEAR, NO_WEIGHT, RIDGE, TREE, estimator_for, make_data

from automl_forge.core.agents.preprocessor import preprocess
from automl_forge.core.processing import registry
from automl_forge.core.schemas import ColumnOverride, PreprocessingOptions
from automl_forge.core.transformers.boolean_map import BooleanMapper
from automl_forge.core.transformers.winsorizer import Winsorizer
from automl_forge.core.transformers.zscore_capper import ZScoreCapper


def build(plugin, task="binary", options=None, overrides=None, seed=0, **data):
    X, y, types = make_data(task, **data)
    res = preprocess(
        X, y, types, task, options or PreprocessingOptions(), overrides or {}, [plugin], seed=7
    )
    return res, res.make_pipeline(plugin, estimator_for(plugin, task)), X, y


def numeric_branch(pipe):
    ct = (pipe.regressor if hasattr(pipe, "regressor") else pipe).named_steps["preprocess"]
    return {
        name: [s for s, _ in t.steps] for name, t, _ in ct.transformers if name.startswith("num_")
    }


# --- every registry option builds, fits and transforms --------------------------------------------------
@pytest.mark.parametrize("opt", registry.options(), ids=lambda o: f"{o.step}={o.value}")
def test_each_option_builds_and_fits(opt):
    rng = np.random.default_rng(0)
    y = np.r_[np.zeros(150), np.ones(50)].astype(int)
    obj = opt.build({"task": "binary", "keep_percent": 50, "minority_in_fold": 40}, 0)
    if opt.step == "target_transform":
        if obj is not None:
            assert set(obj) in ({"func", "inverse_func"}, {"transformer"})
        return
    if obj is None:
        return
    if opt.step == "imbalance":
        Xr, yr = obj.fit_resample(rng.normal(size=(200, 3)), y)
        assert len(yr) >= 200 or opt.value == "undersample"
    elif opt.step in ("categorical_imputation", "encoding"):
        cats = pd.DataFrame({"c": rng.choice(list("abc"), 200)})
        out = (
            obj.fit(cats, y).transform(cats) if opt.step == "encoding" else obj.fit_transform(cats)
        )
        assert len(out) == 200
    elif opt.step == "missing_indicators":
        X = rng.normal(size=(200, 3))
        X[::7, 1] = np.nan
        assert obj.fit_transform(X).shape[1] == 1
    else:
        X = rng.normal(size=(200, 4))
        X[::9, 0] = np.nan if opt.step == "numeric_imputation" else 0.0
        assert len(obj.fit_transform(X, y)) == 200


def test_every_algorithm_option_value_is_registered():
    from typing import get_args

    for step, field in {
        "numeric_imputation": "numeric_imputation",
        "categorical_imputation": "categorical_imputation",
        "outliers": "outliers",
        "scaling": "scaling",
        "encoding": "encoding",
        "imbalance": "imbalance",
        "target_transform": "target_transform",
    }.items():
        allowed = set(get_args(PreprocessingOptions.model_fields[field].annotation)) - {"auto"}
        registered = {o.value for o in registry.options(step)}
        assert allowed <= registered, (step, allowed - registered)


def test_the_documented_example_is_a_working_option_with_no_other_change(tmp_path):
    """MENU_CARD.md §17, run as a new file in processing/steps/: menu, validation, plan, training."""
    root = Path(__file__).parents[3]
    doc = (root / "docs" / "MENU_CARD.md").read_text(encoding="utf-8").split("\n## 17.")[1]
    (tmp_path / "quantile.py").write_text(doc.split("```python")[1].split("```")[0], "utf-8")
    code = f"""
import uuid
import numpy as np, pandas as pd
from automl_forge.core.processing import steps
steps.__path__.append({str(tmp_path)!r})
from automl_forge.core.agents.preprocessor import preprocess
from automl_forge.core.job_config import JobConfig
from automl_forge.core.jobplan import plan_job
from automl_forge.core.menu import build_menu
from automl_forge.core import registry
fields = {{f["key"]: f for s in build_menu({{}}, 0, "binary", [])["sections"] for f in s["fields"]}}
choice = next(c for c in fields["preprocessing.scaling"]["choices"] if c["value"] == "quantile")
assert choice["label"] == "Quantile (normal)" and choice["help"]
rng = np.random.default_rng(0)
df = pd.DataFrame({{"a": rng.lognormal(size=200), "b": rng.normal(size=200)}})
df["y"] = np.where(df.b + rng.normal(size=200) > 0, "yes", "no")
cfg = JobConfig(dataset_id=uuid.uuid4(), target="y", preprocessing={{"scaling": "quantile"}},
                algorithms=["logistic_regression"])
plan = plan_job(df, cfg)
assert plan["errors"] == [] and "scaling=quantile" in plan["pipelines"]["logistic_regression"]
plugin = registry.get("logistic_regression")
prep = preprocess(df[["a", "b"]], (df.y == "yes").astype(int), {{"a": "numeric", "b": "numeric"}},
                  "binary", cfg.preprocessing, {{}}, [plugin])
pipe = prep.make_pipeline(plugin, plugin.build("binary", {{}}, 0)).fit(df[["a", "b"]], df.y == "yes")
assert "QuantileTransformer" in repr(pipe.named_steps["preprocess"])
"""
    run = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, cwd=root)
    assert run.returncode == 0, run.stderr


def test_duplicate_registration_is_rejected():
    first = registry.options()[0]
    with pytest.raises(ValueError, match="Duplicate"):
        registry.register(first)


def test_unknown_option_is_a_clear_error():
    with pytest.raises(KeyError, match="Unknown"):
        registry.get("scaling", "banana")


# --- transformers ------------------------------------------------------------------------------------------------
def test_winsorizer_caps_by_iqr_and_skips_flat_columns():
    x = np.c_[np.r_[np.arange(100.0), 1e6], np.r_[np.zeros(100), 1.0]]
    w = Winsorizer(1.5).fit(x)
    out = w.transform(x)
    assert out[:, 0].max() < 1e3 and out[-1, 1] == 1.0  # flag column untouched
    assert len(out) == len(x)  # capping, never removing


def test_zscore_capper():
    x = np.r_[rng_normal(1000), 50.0].reshape(-1, 1)
    out = ZScoreCapper(3.0).fit(x).transform(x)
    assert out.max() < 10 and out.shape == x.shape


def rng_normal(n):
    return np.random.default_rng(1).normal(size=n)


def test_boolean_mapper():
    out = BooleanMapper().fit_transform(
        np.array([["Yes"], ["no"], ["Y"], [None], ["maybe"], [1], [0]], dtype=object)
    )
    assert (
        out[:3, 0].tolist() == [1.0, 0.0, 1.0]
        and np.isnan(out[3:5, 0]).all()
        and out[5:, 0].tolist() == [1.0, 0.0]
    )


# --- pipeline structure ---------------------------------------------------------------------------------------------
def test_step_order_matches_the_menu_card():
    opts = PreprocessingOptions(
        feature_selection={"method": "variance"}, pca={"enabled": True}, imbalance="undersample"
    )
    _, pipe, *_ = build(LINEAR, options=opts)
    assert isinstance(pipe, ImbPipeline)
    assert [n for n, _ in pipe.steps] == ["preprocess", "select", "pca", "sampler", "model"]
    _, plain, *_ = build(TREE)
    assert isinstance(plain, Pipeline) and not isinstance(plain, ImbPipeline)
    assert [n for n, _ in plain.steps] == ["preprocess", "model"]


def test_numeric_branch_order_imputer_capper_skew_scaler():
    opts = PreprocessingOptions(
        outliers="iqr_cap", skew_transform="yeo_johnson", scaling="standard"
    )
    _, pipe, *_ = build(LINEAR, options=opts)
    assert ["impute", "cap", "skew", "scale"] in numeric_branch(pipe).values()


def test_trees_get_no_scaler_or_capper_and_linear_models_get_both_under_auto():
    _, tree, *_ = build(TREE)
    assert all(
        "scale" not in steps and "cap" not in steps for steps in numeric_branch(tree).values()
    )
    _, lin, *_ = build(LINEAR)
    branches = numeric_branch(lin)
    assert all("scale" in steps for steps in branches.values())
    assert any("cap" in steps for steps in branches.values())  # `outl` has > 1% outliers


def test_class_weight_applies_only_to_models_that_support_it():
    skew = {"binary": ...}  # noqa: F841
    X, y, types = make_data("binary")
    y = pd.Series(np.where(np.arange(len(y)) < 25, "yes", "no"))  # 8% minority -> auto class_weight
    for plugin, expected in [(LINEAR, "balanced"), (NO_WEIGHT, None)]:
        res = preprocess(X, y, types, "binary", PreprocessingOptions(), {}, [plugin])
        pipe = res.make_pipeline(plugin, estimator_for(plugin, "binary"))
        got = pipe.named_steps["model"].get_params().get("class_weight")
        assert got == expected
        if plugin is NO_WEIGHT:
            assert (
                isinstance(pipe, ImbPipeline)
                and type(pipe.named_steps["sampler"]).__name__ == "SMOTE"
            )


def test_factory_returns_fresh_unfitted_pipelines_and_never_touches_the_estimator():
    res, pipe, X, y = build(LINEAR)
    est = estimator_for(LINEAR, "binary")
    p1, p2 = res.make_pipeline(LINEAR, est), res.make_pipeline(LINEAR, est)
    assert p1 is not p2 and p1.named_steps["model"] is not est
    p1.fit(X, y)
    assert not hasattr(est, "coef_") and not hasattr(p2.named_steps["model"], "coef_")


def test_target_transform_wraps_the_pipeline():
    opts = PreprocessingOptions(target_transform="log1p")
    _, pipe, X, y = build(RIDGE, "regression", opts)
    assert isinstance(pipe, TransformedTargetRegressor)
    pred = pipe.fit(X, y).predict(X)
    assert (pred > -1).all() and np.isfinite(pred).all() and abs(pred.mean() - y.mean()) < y.std()
    _, pipe, X, y = build(RIDGE, "regression", PreprocessingOptions(target_transform="yeo_johnson"))
    assert np.isfinite(pipe.fit(X, y).predict(X)).all()


def test_feature_selection_and_pca_shrink_the_feature_space():
    _, base, X, y = build(
        LINEAR, options=PreprocessingOptions(encoding="onehot", max_onehot_levels=50)
    )
    full = len(base.fit(X, y)[:-1].get_feature_names_out())
    for fs in ("variance", "mutual_info", "model_based"):
        _, pipe, X, y = build(
            LINEAR,
            options=PreprocessingOptions(
                encoding="onehot",
                max_onehot_levels=50,
                feature_selection={"method": fs, "keep_percent": 30},
            ),
        )
        n = len(pipe.fit(X, y)[:-1].get_feature_names_out())
        assert 1 <= n <= full and (n < full or fs == "variance"), fs  # variance may keep everything
    _, pipe, X, y = build(
        LINEAR, options=PreprocessingOptions(pca={"enabled": True, "variance": 0.8})
    )
    assert len(pipe.fit(X, y)[:-1].get_feature_names_out()) < full


@pytest.mark.parametrize("encoding", ["onehot", "ordinal", "target"])
def test_unseen_category_at_predict_time_does_not_raise(encoding):
    _, pipe, X, y = build(LINEAR, options=PreprocessingOptions(encoding=encoding))
    pipe.fit(X, y)
    new = X.head(5).copy()
    new["city"], new["many"] = "NEVER_SEEN", "ALSO_NEW"
    assert len(pipe.predict(new)) == 5


def test_missing_values_at_predict_time_are_imputed():
    _, pipe, X, y = build(LINEAR)
    pipe.fit(X, y)
    new = X.head(5).copy()
    new[:] = np.nan
    assert len(pipe.predict(new)) == 5


def test_fitted_pipeline_pickles_and_predicts_identically(tmp_path):
    _, pipe, X, y = build(TREE, options=PreprocessingOptions(imbalance="smote"))
    pipe.fit(X, y)
    joblib.dump(pipe, tmp_path / "m.joblib")
    again = joblib.load(tmp_path / "m.joblib")
    assert (again.predict(X) == pipe.predict(X)).all()


def test_feature_names_are_available_for_explainability():
    _, pipe, X, y = build(LINEAR)
    names = pipe.fit(X, y)[:-1].get_feature_names_out()
    assert (
        "city_a" in names
        and "num" in names
        and any(n.startswith("missingindicator_") for n in names)
    )


def test_user_overrides_reach_the_pipeline():
    ov = {"num": ColumnOverride(imputation="median", outliers="zscore_cap")}
    _, pipe, X, y = build(LINEAR, overrides=ov)
    ct = pipe.named_steps["preprocess"]
    branch = next(t for n, t, cols in ct.transformers if cols == ["num"])
    assert branch.named_steps["impute"].strategy == "median"
    assert isinstance(branch.named_steps["cap"], ZScoreCapper)


# --- combinatorial: any valid option set resolves, builds and fits ----------------------------------------------------
@st.composite
def option_sets(draw, task):
    fs = draw(st.sampled_from(["none", "variance", "mutual_info", "model_based"]))
    imb = (
        ["auto", "none"]
        if task == "regression"
        else ["auto", "class_weight", "smote", "undersample", "none"]
    )
    return PreprocessingOptions(
        numeric_imputation=draw(
            st.sampled_from(["auto", "mean", "median", "most_frequent", "constant_zero", "knn"])
        ),
        categorical_imputation=draw(st.sampled_from(["auto", "most_frequent", "constant_missing"])),
        missing_indicators=draw(st.sampled_from(["auto", "on", "off"])),
        outliers=draw(st.sampled_from(["auto", "none", "iqr_cap", "zscore_cap"])),
        skew_transform=draw(st.sampled_from(["none", "yeo_johnson"])),
        scaling=draw(st.sampled_from(["auto", "standard", "minmax", "robust", "none"])),
        encoding=draw(st.sampled_from(["auto", "onehot", "ordinal", "target"])),
        max_onehot_levels=draw(st.integers(2, 60)),
        feature_selection={"method": fs, "keep_percent": draw(st.integers(10, 100))},
        pca={"enabled": draw(st.booleans()), "variance": draw(st.floats(0.5, 0.99))},
        imbalance=draw(st.sampled_from(imb)),
        target_transform=draw(st.sampled_from(["none", "log1p", "yeo_johnson"]))
        if task == "regression"
        else "none",
    )


PROP = settings(
    max_examples=int(os.environ.get("HYPOTHESIS_EXAMPLES", 25)),
    deadline=None,
    suppress_health_check=[HealthCheck.too_slow],
)


@pytest.mark.parametrize("task", ["binary", "multiclass", "regression"])
def test_any_valid_config_resolves_and_every_pipeline_fits(task):
    X, y, types = make_data(task, n=300)
    plugins = [RIDGE, TREE] if task == "regression" else [LINEAR, TREE, NO_WEIGHT]
    yy = y if task == "regression" else y

    @PROP
    @given(option_sets(task))
    def run(options):
        res = preprocess(X, yy, types, task, options, {}, plugins, seed=3)
        for plugin in plugins:
            pipe = res.make_pipeline(plugin, estimator_for(plugin, task))
            pipe.fit(X, yy)
            assert len(pipe.predict(X.head(10))) == 10

    run()


def test_preview_and_real_run_give_the_same_plan_for_the_same_statistics():
    from automl_forge.core.planning import resolve_plan

    X, y, types = make_data("binary")
    res = preprocess(X, y, types, "binary", PreprocessingOptions(), {}, ALL)
    again = resolve_plan(res.stats, PreprocessingOptions(), {}, "binary", ALL)
    assert again.to_dict() == res.plan.to_dict()


def test_numeric_category_codes_with_gaps_get_a_missing_level():
    """Day of week from a date column with gaps: float codes next to a text column."""
    X = pd.DataFrame({"day": [0.0, 2.0, np.nan, 2.0], "city": ["a", None, "b", "a"]})
    step = registry.get("categorical_imputation", "constant_missing").build({}, 0)
    out = step.fit_transform(X)
    assert out[:, 0].tolist() == ["0", "2", "__missing__", "2"]
    assert out[:, 1].tolist() == ["a", "__missing__", "b", "a"]
    assert list(step.get_feature_names_out()) == ["day", "city"]
    new = pd.DataFrame({"day": [2], "city": ["a"]})  # an int column when nothing is missing
    assert step.transform(new).tolist() == [["2", "a"]]
