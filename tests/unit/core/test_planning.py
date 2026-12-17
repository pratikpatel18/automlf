import json

import pytest
from tests.plugins import ALL, LINEAR, RIDGE, TREE

from automl_forge.core.planning import PlanValidationError, plan_audit, resolve_plan
from automl_forge.core.schemas import ColumnOverride, PreprocessingOptions


def stats(**kw):
    base = {
        "n_train": 1000,
        "imbalance_ratio": 0.5,
        "minority_count": 300,
        "target_min": 1.0,
        "columns": {
            "age": {"type": "numeric", "missing_pct": 0.10, "skew": 0.2, "outlier_pct": 0.05},
            "income": {"type": "numeric", "missing_pct": 0.0, "skew": 2.5, "outlier_pct": 0.0},
            "city": {"type": "categorical", "missing_pct": 0.02, "n_levels": 5},
            "zip": {"type": "categorical", "missing_pct": 0.30, "n_levels": 80},
            "vip": {"type": "boolean", "missing_pct": 0.0, "n_levels": 2},
        },
    }
    return base | kw


def plan(options=None, overrides=None, task="binary", st=None, plugins=None, **kw):
    return resolve_plan(
        st or stats(), options or PreprocessingOptions(), overrides, task, plugins or ALL, **kw
    )


def rule(exc_info):
    return {e["rule"] for e in exc_info.value.errors}


# --- precedence: column override > explicit global > auto ----------------------------------------
def test_numeric_imputation_precedence():
    assert plan().columns["age"].imputation.value == "mean"  # |skew| 0.2 <= 1
    assert plan().columns["income"].imputation.value == "median"  # |skew| 2.5 > 1
    assert plan().columns["age"].imputation.by == "auto"
    g = plan(PreprocessingOptions(numeric_imputation="most_frequent"))
    assert (
        g.columns["age"].imputation.value == "most_frequent"
        and g.columns["age"].imputation.by == "user"
    )
    o = plan(
        PreprocessingOptions(numeric_imputation="most_frequent"),
        {"age": ColumnOverride(imputation="median")},
    )
    assert (
        o.columns["age"].imputation.value == "median"
        and "override" in o.columns["age"].imputation.reason
    )
    assert o.columns["income"].imputation.value == "most_frequent"  # other columns follow global


def test_categorical_imputation_precedence():
    assert plan().columns["city"].imputation.value == "most_frequent"  # 2% <= 5%
    assert plan().columns["zip"].imputation.value == "constant_missing"  # 30% > 5%
    g = plan(PreprocessingOptions(categorical_imputation="constant_missing"))
    assert g.columns["city"].imputation.value == "constant_missing"
    o = plan(
        PreprocessingOptions(categorical_imputation="constant_missing"),
        {"city": ColumnOverride(imputation="most_frequent")},
    )
    assert (
        o.columns["city"].imputation.value == "most_frequent"
        and o.columns["zip"].imputation.value == "constant_missing"
    )


def test_encoding_precedence():
    assert (
        plan().columns["city"].encoding.value == "onehot"
        and plan().columns["zip"].encoding.value == "target"
    )
    assert (
        plan(PreprocessingOptions(max_onehot_levels=100)).columns["zip"].encoding.value == "onehot"
    )
    assert plan(PreprocessingOptions(encoding="ordinal")).columns["city"].encoding.by == "user"
    o = plan(PreprocessingOptions(encoding="ordinal"), {"city": ColumnOverride(encoding="target")})
    assert (
        o.columns["city"].encoding.value == "target"
        and o.columns["zip"].encoding.value == "ordinal"
    )


def test_outlier_precedence_and_model_dependence():
    p = plan()
    assert (
        p.pipelines["logistic_regression"].outliers["age"].value == "iqr_cap"
    )  # 5% > 1%, scale-sensitive
    assert p.pipelines["logistic_regression"].outliers["income"].value == "none"  # 0% outliers
    assert p.pipelines["random_forest"].outliers["age"].value == "none"  # trees: never auto-capped
    g = plan(PreprocessingOptions(outliers="zscore_cap"))
    assert (
        g.pipelines["random_forest"].outliers["age"].value == "zscore_cap"
    )  # explicit applies to all models
    o = plan(PreprocessingOptions(outliers="zscore_cap"), {"age": ColumnOverride(outliers="none")})
    assert o.pipelines["random_forest"].outliers["age"].value == "none"
    assert o.pipelines["random_forest"].outliers["income"].value == "zscore_cap"


def test_scaling_auto_follows_the_model_and_explicit_applies_to_all():
    p = plan()
    assert p.pipelines["logistic_regression"].scaling.value == "standard"
    assert p.pipelines["random_forest"].scaling.value == "none"
    assert (
        plan(PreprocessingOptions(scaling="robust")).pipelines["random_forest"].scaling.value
        == "robust"
    )


def test_pca_forces_standard_scaling_and_warns():
    p = plan(PreprocessingOptions(scaling="none", pca={"enabled": True}))
    s = p.pipelines["random_forest"].scaling
    assert s.value == "standard" and s.by == "system"
    assert "W-02" in {w["code"] for w in p.warnings}


def test_missing_indicator_and_skew_rules():
    p = plan()
    assert p.columns["age"].indicator.value == "on" and p.columns["income"].indicator.value == "off"
    assert (
        plan(PreprocessingOptions(missing_indicators="on")).columns["income"].indicator.value
        == "on"
    )
    assert (
        plan(PreprocessingOptions(missing_indicators="off")).columns["age"].indicator.value == "off"
    )
    assert plan().columns["income"].skew.value == "none"
    sk = plan(PreprocessingOptions(skew_transform="yeo_johnson")).columns
    assert sk["income"].skew.value == "yeo_johnson" and sk["age"].skew.value == "none"


# --- imbalance ----------------------------------------------------------------------------------------
def test_imbalance_auto_rules():
    skewed = stats(imbalance_ratio=0.1, minority_count=100)
    p = plan(st=skewed)
    assert p.pipelines["logistic_regression"].imbalance.value == "class_weight"
    assert p.pipelines["xgboost"].imbalance.value == "smote"  # no class-weight support
    assert plan().pipelines["xgboost"].imbalance.value == "none"  # ratio 0.5


def test_explicit_class_weight_on_unsupported_model_is_none_decided_by_system():
    p = plan(PreprocessingOptions(imbalance="class_weight"))
    d = p.pipelines["xgboost"].imbalance
    assert (d.value, d.by) == ("none", "system") and "class weights" in d.reason
    assert p.pipelines["logistic_regression"].imbalance.value == "class_weight"


def test_auto_smote_falls_back_when_minority_too_small():
    p = plan(st=stats(imbalance_ratio=0.01, minority_count=5))
    assert (
        p.pipelines["xgboost"].imbalance.value == "none"
        and p.pipelines["xgboost"].imbalance.by == "system"
    )


def test_regression_has_no_imbalance_handling():
    p = plan(task="regression", plugins=[RIDGE])
    assert p.pipelines["ridge"].imbalance.value == "none"


# --- validation V-06 ... V-11 --------------------------------------------------------------------------
def test_v06_imbalance_for_regression():
    with pytest.raises(PlanValidationError) as e:
        plan(PreprocessingOptions(imbalance="smote"), task="regression")
    assert rule(e) == {"V-06"}
    plan(PreprocessingOptions(imbalance="none"), task="regression")  # allowed


def test_v07_target_transform():
    with pytest.raises(PlanValidationError) as e:
        plan(PreprocessingOptions(target_transform="yeo_johnson"), task="binary")
    assert rule(e) == {"V-07"}
    with pytest.raises(PlanValidationError) as e:
        plan(
            PreprocessingOptions(target_transform="log1p"),
            st=stats(target_min=-3.0),
            task="regression",
        )
    assert rule(e) == {"V-07"}
    plan(PreprocessingOptions(target_transform="log1p"), task="regression")


def test_v08_knn_row_limit():
    big = stats(n_train=100_001)
    with pytest.raises(PlanValidationError) as e:
        plan(PreprocessingOptions(numeric_imputation="knn"), st=big)
    assert rule(e) == {"V-08"}
    with pytest.raises(PlanValidationError):  # also through a column override
        plan(overrides={"age": ColumnOverride(imputation="knn")}, st=big)
    plan(PreprocessingOptions(numeric_imputation="knn"), st=stats(n_train=100_000))


def test_v09_onehot_levels():
    with pytest.raises(PlanValidationError) as e:
        plan(
            PreprocessingOptions(encoding="onehot"),
            st=stats(
                columns=stats()["columns"]
                | {"zip": {"type": "categorical", "missing_pct": 0, "n_levels": 101}}
            ),
        )
    assert rule(e) == {"V-09"}
    with pytest.raises(PlanValidationError):
        plan(
            overrides={"zip": ColumnOverride(encoding="onehot")},
            st=stats(
                columns=stats()["columns"]
                | {"zip": {"type": "categorical", "missing_pct": 0, "n_levels": 101}}
            ),
        )
    plan(overrides={"zip": ColumnOverride(encoding="onehot")})  # 80 levels is fine


def test_v10_smote_feasibility():
    with pytest.raises(PlanValidationError) as e:
        plan(PreprocessingOptions(imbalance="smote"), st=stats(minority_count=7))  # 7 * 4/5 = 5 < 6
    assert rule(e) == {"V-10"}
    plan(PreprocessingOptions(imbalance="smote"), st=stats(minority_count=8))  # 6
    plan(PreprocessingOptions(imbalance="smote"), st=stats(minority_count=10), cv_folds=10)  # 9


@pytest.mark.parametrize(
    "overrides",
    [
        {"ghost": ColumnOverride(imputation="mean")},  # unknown column
        {"city": ColumnOverride(imputation="mean")},  # numeric strategy on categorical
        {"age": ColumnOverride(imputation="constant_missing")},  # categorical strategy on numeric
        {"age": ColumnOverride(encoding="onehot")},  # encoding on numeric
        {"city": ColumnOverride(outliers="iqr_cap")},  # outliers on categorical
    ],
)
def test_v11_override_fit(overrides):
    with pytest.raises(PlanValidationError) as e:
        plan(overrides=overrides)
    assert rule(e) == {"V-11"}


def test_excluded_override_may_name_a_missing_column():
    plan(overrides={"gone": ColumnOverride(type="exclude")})


def test_all_failures_are_reported_together():
    with pytest.raises(PlanValidationError) as e:
        options = PreprocessingOptions(imbalance="smote", target_transform="log1p")
        plan(options, st=stats(target_min=-1.0), task="regression")
    assert rule(e) == {"V-06", "V-07"}


# --- warnings, audit, serialisation ------------------------------------------------------------------------
def test_w01_ordinal_with_linear_model_only():
    assert "W-01" in {
        w["code"]
        for w in plan(PreprocessingOptions(encoding="ordinal"), plugins=[LINEAR, TREE]).warnings
    }
    assert "W-01" not in {
        w["code"] for w in plan(PreprocessingOptions(encoding="ordinal"), plugins=[TREE]).warnings
    }
    assert "W-01" not in {w["code"] for w in plan(plugins=[LINEAR]).warnings}


def test_w06_severe_imbalance_without_handling():
    st = stats(imbalance_ratio=0.03, minority_count=30)
    assert "W-06" in {
        w["code"] for w in plan(PreprocessingOptions(imbalance="none"), st=st).warnings
    }
    assert "W-06" not in {w["code"] for w in plan(st=st).warnings}


def test_audit_entries_carry_decided_by_and_reasons():
    entries = plan_audit(
        plan(
            PreprocessingOptions(encoding="ordinal"),
            {"age": ColumnOverride(imputation="median")},
            plugins=[LINEAR],
        )
    )
    assert all(e.stage == "preprocess" and e.reason for e in entries)
    imp = next(e for e in entries if e.action == "impute" and e.column == "age")
    assert imp.decided_by == "user" and "override" in imp.reason
    enc = next(e for e in entries if e.column == "city")
    assert enc.action == "encode_ordinal" and enc.decided_by == "user"
    assert any(
        e.action == "imbalance" and e.params["algorithm"] == "logistic_regression" for e in entries
    )


def test_plan_is_json_serialisable_and_deterministic():
    a, b = plan().to_dict(), plan().to_dict()
    assert json.dumps(a) == json.dumps(b)
    assert set(a["pipelines"]) == {"logistic_regression", "random_forest", "xgboost"}
