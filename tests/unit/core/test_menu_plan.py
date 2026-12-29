import json
import os
import uuid
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from pydantic import ValidationError

from automl_forge.core import jobplan, menu, registry
from automl_forge.core.agents.cleaner import clean
from automl_forge.core.agents.preprocessor import preprocess
from automl_forge.core.agents.splitter import apply_split, split
from automl_forge.core.job_config import PRESETS, JobConfig, resolve_defaults
from automl_forge.core.jobplan import plan_job
from automl_forge.core.schemas import ColumnOverride, PreprocessingOptions

SNAPSHOT = Path(__file__).parent / "snapshots" / "menu_generic.json"
ZERO = uuid.UUID(int=0)


def make_df(n=600, task="binary", seed=0):
    rng = np.random.default_rng(seed)
    df = pd.DataFrame(
        {
            "a": rng.normal(size=n),
            "b": rng.exponential(size=n),
            "c": rng.integers(0, 50, n).astype(float),
            "city": rng.choice(["Paris", "Rome", "Oslo", "Kyiv"], n),
        }
    )
    df.loc[rng.choice(n, 30, replace=False), "a"] = np.nan
    signal = df["a"].fillna(0) + 0.5 * df["b"] + rng.normal(0, 0.5, n)
    if task == "regression":
        df["y"] = signal * 3 + 10
    elif task == "multiclass":
        df["y"] = np.digitize(signal, np.quantile(signal, [0.33, 0.66]))
    else:
        df["y"] = (signal > np.median(signal)).astype(int)
    return df


def cfg(**kw):
    kw.setdefault("target", "y")
    return JobConfig(dataset_id=ZERO, **kw)


def rules(result, key="errors", field="rule"):
    return sorted(e[field] for e in result[key])


# --- JobConfig ----------------------------------------------------------------------------
def test_minimal_config_takes_balanced_defaults_and_unknown_keys_are_rejected():
    c = cfg()
    assert (c.preset, c.tuning.mode, c.tuning.budget_minutes, c.evaluation.cv_folds) == (
        "balanced", "optuna", 10, 5,
    )  # fmt: skip
    assert c.algorithms is None and c.evaluation.metric is None
    with pytest.raises(ValidationError):
        cfg(surprise=1)
    with pytest.raises(ValidationError):
        cfg(tuning={"mode": "optuna", "nope": 1})


def test_preset_values_fill_gaps_and_explicit_values_win():
    q = cfg(preset="quick", tuning={"budget_minutes": 7})
    assert (q.tuning.mode, q.tuning.budget_minutes, q.evaluation.cv_folds) == (
        "defaults_only",
        7,
        3,
    )
    t = cfg(preset="thorough")
    assert (t.tuning.budget_minutes, t.explainability.scope, t.explainability.local_samples) == (
        30,
        "top3",
        10,
    )
    assert cfg(preset="custom").tuning.budget_minutes == 10


@pytest.mark.parametrize("preset", ["quick", "balanced", "thorough"])
@pytest.mark.parametrize("task", ["binary", "multiclass", "regression"])
def test_every_preset_resolves_and_plans_for_every_task(preset, task):
    c = resolve_defaults(cfg(preset=preset), task)
    assert c.algorithms and c.evaluation.metric
    assert {str(t) for p in map(registry.get, c.algorithms) for t in p.task_types} >= {task}
    expected = {"quick": 3, "balanced": 4}.get(preset)
    assert expected is None or len(c.algorithms) == expected
    if preset == "thorough":
        assert set(c.algorithms) == {p.key for p in registry.for_task(task)}
    result = plan_job(make_df(task=task), cfg(preset=preset))
    assert result["errors"] == [] and result["task_type"] == task
    assert set(result["pipelines"]) == set(c.algorithms)


# --- V-01 … V-15 ----------------------------------------------------------------------------------
def test_v01_target_must_exist_and_stay_in():
    assert rules(plan_job(make_df(), cfg(target="nope"))) == ["V-01"]
    assert rules(plan_job(make_df(), cfg(data={"exclude_columns": ["y"]}))) == ["V-01"]
    assert rules(plan_job(make_df(), cfg(column_overrides={"y": {"type": "exclude"}}))) == ["V-01"]


def test_v02_task_type_must_fit_the_target():
    df = make_df()
    df["label"] = np.where(df["y"] == 1, "yes", "no")
    assert rules(plan_job(df, cfg(target="label", task_type="regression"))) == ["V-02"]
    assert rules(plan_job(make_df(task="multiclass"), cfg(task_type="binary"))) == ["V-02"]
    assert plan_job(make_df(), cfg(task_type="binary"))["errors"] == []


def test_v03_class_count_and_rows_per_class():
    df = make_df(2000)
    df["wide"] = [f"class{i % 60}" for i in range(2000)]
    assert rules(plan_job(df, cfg(target="wide"))) == ["V-03"]
    one = make_df()
    one["y"] = 1
    assert rules(plan_job(one, cfg())) == ["V-03"]
    tiny = make_df()
    tiny.loc[tiny.index[:3], "y"] = 2  # 3 rows of class 2 < 5 folds
    assert rules(plan_job(tiny, cfg())) == ["V-03"]


def test_v04_and_v05_selection():
    assert rules(plan_job(make_df(), cfg(algorithms=[]))) == ["V-04"]
    assert rules(plan_job(make_df(), cfg(algorithms=["ghost"]))) == ["V-04"]
    assert rules(plan_job(make_df(), cfg(algorithms=["ridge"]))) == ["V-04"]
    assert rules(plan_job(make_df(), cfg(algorithms=["random_forest"] * 2))) == ["V-04"]
    assert rules(plan_job(make_df(), cfg(evaluation={"metric": "rmse"}))) == ["V-05"]
    zeros = make_df(task="regression")
    zeros.loc[zeros.index[:5], "y"] = 0
    assert rules(plan_job(zeros, cfg(evaluation={"metric": "mape"}))) == ["V-05"]
    assert plan_job(make_df(task="regression"), cfg(evaluation={"metric": "mape"}))["errors"] == []


def test_v06_and_v07_task_specific_options():
    reg = make_df(task="regression")
    assert rules(plan_job(reg, cfg(preprocessing={"imbalance": "smote"}))) == ["V-06"]
    assert rules(plan_job(make_df(), cfg(preprocessing={"target_transform": "log1p"}))) == ["V-07"]
    neg = reg.copy()
    neg["y"] -= 100
    assert rules(plan_job(neg, cfg(preprocessing={"target_transform": "log1p"}))) == ["V-07"]


def test_v08_knn_imputation_limit_applies_to_the_full_run_not_the_preview(monkeypatch):
    monkeypatch.setattr(jobplan, "PREVIEW_MAX_ROWS", 1_000)
    monkeypatch.setattr(jobplan, "KNN_MAX_ROWS", 1_500)
    df = make_df(3_000)
    knn = {"numeric_imputation": "knn"}
    assert rules(plan_job(df, cfg(preprocessing=knn))) == ["V-08"]
    assert rules(plan_job(df, cfg(column_overrides={"a": {"imputation": "knn"}}))) == ["V-08"]
    assert plan_job(df, cfg(preprocessing=knn, data={"sample_rows": 1_000}))["errors"] == []


def test_v09_onehot_rejected_for_very_high_cardinality():
    df = make_df(3000)
    df["zip"] = [f"z{i}" for i in np.random.default_rng(1).integers(0, 150, 3000)]
    assert rules(plan_job(df, cfg(preprocessing={"encoding": "onehot"}))) == ["V-09"]
    assert plan_job(df, cfg())["errors"] == []  # auto picks target encoding


def test_v10_smote_needs_enough_minority_rows():
    df = make_df(700)
    df["y"] = 0
    df.loc[df.index[:7], "y"] = 1
    assert rules(plan_job(df, cfg(preprocessing={"imbalance": "smote"}))) == ["V-10"]


def test_v11_override_columns_and_fit():
    assert rules(plan_job(make_df(), cfg(column_overrides={"ghost": {"imputation": "mean"}}))) == [
        "V-11"
    ]
    assert rules(plan_job(make_df(), cfg(column_overrides={"y": {"imputation": "mean"}}))) == [
        "V-11"
    ]
    bad = cfg(column_overrides={"city": {"imputation": "mean"}, "a": {"encoding": "onehot"}})
    assert rules(plan_job(make_df(), bad)) == ["V-11", "V-11"]


def test_v12_excluded_columns_and_at_least_one_feature():
    assert rules(plan_job(make_df(), cfg(data={"exclude_columns": ["ghost"]}))) == ["V-12"]
    everything = cfg(data={"exclude_columns": ["a", "b", "c", "city"]})
    assert rules(plan_job(make_df(), everything)) == ["V-12"]


def test_v13_v14_v15_ranges_are_rejected_when_the_config_is_built():
    for bad in (
        {"tuning": {"budget_minutes": 0}},
        {"tuning": {"budget_minutes": 61}},
        {"tuning": {"max_trials_per_algorithm": 4}},
        {"evaluation": {"cv_folds": 4}},
        {"evaluation": {"test_size": 0.5}},
        {"data": {"sample_rows": 10}},
        {"data": {"seed": -1}},
        {"cleaning": {"high_missing_threshold": 0.1}},
        {"preprocessing": {"max_onehot_levels": 1}},
        {"preprocessing": {"feature_selection": {"keep_percent": 5}}},
        {"preprocessing": {"pca": {"variance": 0.2}}},
        {"eda": {"max_columns": 5}},
        {"eda": {"plot_sample_rows": 10}},
        {"explainability": {"local_samples": 21}},
        {"cleaning": {"missing_tokens": ["x"] * 21}},  # V-14
        {"cleaning": {"missing_tokens": ["x" * 21]}},  # V-14
        {"output": {"report_formats": []}},  # V-15
        {"output": {"report_formats": ["docx"]}},  # V-15
    ):
        with pytest.raises(ValidationError):
            cfg(**bad)


# --- warnings W-01 … W-07 -------------------------------------------------------------------------------
def test_w01_ordinal_with_linear_models():
    r = plan_job(
        make_df(), cfg(preprocessing={"encoding": "ordinal"}, algorithms=["logistic_regression"])
    )
    assert rules(r, "warnings", "code") == ["W-01"]
    r = plan_job(
        make_df(), cfg(preprocessing={"encoding": "ordinal"}, algorithms=["random_forest"])
    )
    assert r["warnings"] == []


def test_w02_pca():
    r = plan_job(make_df(), cfg(preprocessing={"pca": {"enabled": True}}))
    assert "W-02" in rules(r, "warnings", "code")


def test_w03_sampled_models_with_many_rows(monkeypatch):
    monkeypatch.setattr(jobplan, "SAMPLED_MODELS", 100)
    r = plan_job(make_df(), cfg(algorithms=["svm", "random_forest"]))
    assert rules(r, "warnings", "code") == ["W-03"] and "svm" in r["warnings"][0]["message"]
    assert plan_job(make_df(), cfg(algorithms=["random_forest"]))["warnings"] == []


def test_w04_defaults_only_with_a_big_budget():
    r = plan_job(make_df(), cfg(tuning={"mode": "defaults_only", "budget_minutes": 30}))
    assert rules(r, "warnings", "code") == ["W-04"]
    assert plan_job(make_df(), cfg(preset="quick"))["warnings"] == []


def test_w05_leakage_suspect_is_kept_and_warned_when_the_user_asks_for_warn():
    df = make_df()
    df["leak"] = df["y"] * 1.0
    warn = plan_job(df, cfg(cleaning={"leakage_suspects": "warn"}))
    assert rules(warn, "warnings", "code") == ["W-05"]
    drop = plan_job(df, cfg())
    leak = next(c for c in drop["columns"] if c["name"] == "leak")
    assert leak["final_type"] == "dropped" and drop["errors"] == []


def test_w06_severe_imbalance_without_handling():
    df = make_df(1000)
    df["y"] = 0
    df.loc[df.index[:30], "y"] = 1
    r = plan_job(df, cfg(preprocessing={"imbalance": "none"}))
    assert "W-06" in rules(r, "warnings", "code")
    assert "W-06" not in rules(plan_job(df, cfg()), "warnings", "code")


def test_w07_models_that_keep_rows_when_the_zip_should_hold_no_data():
    private = {"output": {"include_cleaned_data": False}}
    r = plan_job(make_df(), cfg(algorithms=["knn", "random_forest"], **private))
    assert rules(r, "warnings", "code") == ["W-07"] and "knn" in r["warnings"][0]["message"]
    r = plan_job(
        make_df(),
        cfg(algorithms=["random_forest"], preprocessing={"numeric_imputation": "knn"}, **private),
    )
    assert "KNN imputation" in r["warnings"][0]["message"]
    assert plan_job(make_df(), cfg(algorithms=["random_forest"], **private))["warnings"] == []
    assert plan_job(make_df(), cfg(algorithms=["knn"]))["warnings"] == []


# --- the preview is the agents' plan ------------------------------------------------------------------------
def test_preview_equals_what_the_agents_resolve():
    df = make_df(task="binary")
    c = cfg(
        preprocessing={"numeric_imputation": "median", "scaling": "robust"},
        column_overrides={"c": {"type": "categorical", "encoding": "onehot"}},
        algorithms=["logistic_regression", "random_forest"],
    )
    got = plan_job(df, c)
    ov = c.column_overrides
    result = clean(df, "y", c.cleaning, ov)
    sp = split(result.df, "y", "binary", seed=42, cv_folds=5)
    X, _, y, _ = apply_split(result.df, "y", sp)
    types = {k: v for k, v in result.column_types.items() if k in X.columns}
    prep = preprocess(X, y, types, "binary", c.preprocessing, ov,
                      [registry.get(k) for k in c.algorithms or []], seed=42)  # fmt: skip
    expected: dict[str, list[tuple[str, str, str]]] = {}
    for a in [*result.audit, *sp.audit, *prep.audit]:
        if a.column and a.column != "y":
            expected.setdefault(a.column, []).append((a.action, a.decided_by, a.reason))
    shown = {
        col["name"]: [(s["action"], s["decided_by"], s["reason"]) for s in col["steps"]]
        for col in got["columns"]
        if col["steps"]
    }
    assert shown == expected
    assert set(got["pipelines"]) == {"logistic_regression", "random_forest"}
    assert any(s == "scaling=robust" for s in got["pipelines"]["logistic_regression"])
    assert next(c for c in got["columns"] if c["name"] == "c")["final_type"] == "categorical"
    assert json.dumps(got)  # JSON-safe


def test_user_decisions_are_marked_user_and_dropped_columns_dropped():
    df = make_df()
    df["row_id"] = np.arange(len(df))
    df["joined"] = pd.date_range("2023-01-01", periods=len(df)).strftime("%Y-%m-%d")
    got = plan_job(df, cfg(preprocessing={"numeric_imputation": "median"}))
    by = {c["name"]: c for c in got["columns"]}
    assert by["row_id"]["final_type"] == "dropped"
    assert by["joined"]["final_type"] == "datetime"  # replaced by its parts, so it has no type left
    impute = next(s for s in by["a"]["steps"] if s["action"] == "impute")
    assert impute["decided_by"] == "user" and impute["detail"] == "median"
    assert "detail" not in next(s for s in by["row_id"]["steps"] if s["action"] == "drop_column")


def test_preview_samples_large_data_stratified(monkeypatch):
    monkeypatch.setattr(jobplan, "PREVIEW_MAX_ROWS", 1_000)
    df = make_df(5_000)
    df["y"] = [1] * 15 + [0] * 4_985  # its share is 3 of 1,000 rows: too few for the folds
    assert plan_job(df, cfg())["errors"] == []


# --- the menu --------------------------------------------------------------------------------------------------------------
def fields(m):
    return {f["key"]: f for s in m["sections"] for f in s["fields"]}


def test_menu_defaults_are_valid_choices_and_match_the_schema():
    m = menu.build_menu({}, 0, None, [])
    f = fields(m)
    defaults = JobConfig(dataset_id=ZERO, target="_").model_dump(mode="json")
    assert f["preprocessing.scaling"]["default"] == defaults["preprocessing"]["scaling"] == "auto"
    assert f["tuning.budget_minutes"] | {} and (
        f["tuning.budget_minutes"]["min"],
        f["tuning.budget_minutes"]["max"],
    ) == (1, 60)
    assert f["data.sample_rows"]["min"] == 1_000
    for key, field in f.items():
        if (
            field["type"] == "select"
            and field["default"] is not None
            and key != "evaluation.metric"
        ):
            assert field["default"] in [c["value"] for c in field["choices"]], key
    assert [s["key"] for s in m["sections"]][:3] == ["dataset", "cleaning", "preprocessing"]
    assert m["presets"] == list(PRESETS) and m["preset_values"] == PRESETS
    assert {c["value"] for c in f["preprocessing.encoding"]["choices"]} == {
        "auto",
        "onehot",
        "ordinal",
        "target",
    }


def test_menu_disables_options_that_do_not_fit_the_task():
    reg = fields(menu.build_menu({}, 1000, "regression", []))
    clf = fields(menu.build_menu({}, 1000, "binary", []))

    def choice(f, key, value):
        return next(c for c in f[key]["choices"] if c["value"] == value)

    assert choice(reg, "preprocessing.imbalance", "smote") == {
        "value": "smote", "label": "SMOTE", "help": "Synthesize minority rows (training folds only)",
        "disabled": True, "disabled_reason": "Only for classification",
    }  # fmt: skip
    assert choice(clf, "preprocessing.imbalance", "smote")["disabled"] is False
    assert (
        choice(clf, "preprocessing.target_transform", "log1p")["disabled_reason"]
        == "Only for regression"
    )
    assert choice(reg, "preprocessing.target_transform", "log1p")["disabled"] is False
    assert choice(reg, "preprocessing.numeric_imputation", "auto")["help"].startswith(
        "Median if skewed"
    )
    assert [c["value"] for c in reg["algorithms"]["choices"]] == [
        p.key for p in registry.for_task("regression")
    ]
    assert (
        reg["evaluation.metric"]["default"] == "rmse"
        and clf["evaluation.metric"]["default"] == "roc_auc"
    )
    assert {c["value"] for c in clf["evaluation.metric"]["choices"]} >= {"roc_auc", "log_loss"}
    assert "rmse" not in {c["value"] for c in clf["evaluation.metric"]["choices"]}


def test_menu_limits_follow_the_dataset():
    summary = {
        "columns": [
            {"name": "z", "inferred_type": "categorical", "n_unique": 500, "missing_pct": 0.0}
        ]
    }
    f = fields(menu.build_menu(summary, 200_000, "binary", []))
    onehot = next(c for c in f["preprocessing.encoding"]["choices"] if c["value"] == "onehot")
    knn = next(c for c in f["preprocessing.numeric_imputation"]["choices"] if c["value"] == "knn")
    assert onehot["disabled"] and knn["disabled"]
    assert f["preprocessing.encoding"]["recommendation_reason"]


def test_menu_recommends_from_the_light_profile():
    def num(name, skew, outliers):
        return {"name": name, "inferred_type": "numeric", "n_unique": 90, "missing_pct": 0.0,
                "stats": {"skew": skew, "outlier_pct": outliers}}  # fmt: skip

    skewed = menu.build_menu({"columns": [num("a", 3.0, 8.0), num("b", 0.1, 0.0)]}, 100, None, [])
    f = fields(skewed)
    assert f["preprocessing.skew_transform"]["recommended"] == "yeo_johnson"
    assert "1 of 2" in f["preprocessing.skew_transform"]["recommendation_reason"]
    assert f["preprocessing.outliers"]["recommendation_reason"].startswith("1 numeric")
    flat = fields(menu.build_menu({"columns": [num("a", 0.1, 0.0)]}, 100, None, []))
    assert "recommendation_reason" not in flat["preprocessing.skew_transform"]
    assert skewed["columns"][0] == {
        "name": "a", "detected_type": "numeric", "missing_pct": 0.0, "n_unique": 90,
        "skew": 3.0, "outlier_pct": 8.0,
    }  # fmt: skip


def test_menu_says_which_models_each_preset_tries():
    got = menu.build_menu({}, 100, "regression", [])["preset_algorithms"]
    assert set(got) == set(PRESETS) and "ridge" in got["quick"]
    assert len(got["quick"]) < len(got["balanced"]) < len(got["thorough"])
    assert menu.build_menu({}, 0, None, [])["preset_algorithms"] == {}  # unknown before a target


def test_generic_menu_matches_the_snapshot():
    m = json.loads(json.dumps(menu.build_menu({}, 0, None, []), sort_keys=True))
    if os.environ.get("UPDATE_SNAPSHOTS") or not SNAPSHOT.exists():
        SNAPSHOT.parent.mkdir(exist_ok=True)
        SNAPSHOT.write_text(json.dumps(m, indent=1, sort_keys=True), encoding="utf-8")
    assert m == json.loads(SNAPSHOT.read_text(encoding="utf-8")), "menu changed: UPDATE_SNAPSHOTS=1"


def test_a_new_processing_option_appears_in_the_menu_and_the_schema_still_decides_validity():
    # the menu lists exactly the values the schema accepts, so it cannot offer something V-xx rejects
    for key in PreprocessingOptions.model_fields:
        f = fields(menu.build_menu({}, 0, None, [])).get(f"preprocessing.{key}")
        if f and f["type"] == "select":
            for c in f["choices"]:
                PreprocessingOptions(**{key: c["value"]})
    assert ColumnOverride(type="exclude").type == "exclude"
