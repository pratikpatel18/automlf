import numpy as np
import pandas as pd
import pytest
from scipy import stats as sps

from automl_forge.core.agents.profiler import (
    TargetError,
    column_warnings,
    leakage_warnings,
    profile,
    suggest_task,
)
from automl_forge.core.eda import run_eda
from automl_forge.core.eda._data import prepare
from automl_forge.core.eda.association import association
from automl_forge.core.eda.bivariate import bivariate, eta_squared
from automl_forge.core.eda.correlations import cramers_v
from automl_forge.core.eda.report import render_report

rng = np.random.default_rng(7)


# --- task detection -------------------------------------------------------------------
@pytest.mark.parametrize(
    ("y", "task", "n_classes"),
    [
        (pd.Series(["a", "b"] * 50), "binary", 2),
        (pd.Series([0, 1] * 50), "binary", 2),
        (pd.Series(list("abcd") * 25), "multiclass", 4),
        (pd.Series(list(range(15)) * 10), "multiclass", 15),  # numeric, <= 20 unique
        (pd.Series(rng.normal(size=100)), "regression", None),
        (pd.Series(list(range(21)) * 5), "regression", None),  # > 20 unique
        (pd.Series([str(i) + ".5" for i in range(100)]), "regression", None),  # numeric text
        (pd.Series([f"c{i % 50}" for i in range(200)]), "multiclass", 50),  # exactly 50 allowed
    ],
)
def test_task_detection(y, task, n_classes):
    r = suggest_task(y)
    assert (r["task_type"], r["n_classes"]) == (task, n_classes)


def test_too_many_or_too_few_classes_is_v03():
    with pytest.raises(TargetError, match="V-03"):
        suggest_task(pd.Series([f"c{i % 51}" for i in range(300)]))
    with pytest.raises(TargetError, match="V-03"):
        suggest_task(pd.Series(["a"] * 20))
    with pytest.raises(TargetError):
        suggest_task(pd.Series([np.nan] * 5))


def test_task_override_is_checked():
    assert suggest_task(pd.Series(list(range(10)) * 5), "regression")["task_type"] == "regression"
    with pytest.raises(TargetError):
        suggest_task(pd.Series(["a", "b"] * 20), "regression")
    with pytest.raises(TargetError):
        suggest_task(pd.Series(["a", "b"] * 20), "multiclass")


def test_class_facts_and_warnings():
    y = pd.Series(["no"] * 90 + ["yes"] * 9 + [None])
    r = suggest_task(y)
    assert r["class_balance"] == {
        "no": pytest.approx(90 / 99, abs=1e-5),
        "yes": pytest.approx(9 / 99, abs=1e-5),
    }
    assert r["imbalance_ratio"] == pytest.approx(0.1)
    assert {w["code"] for w in r["warnings"]} == {"imbalance", "target_missing"}
    assert suggest_task(pd.Series(rng.uniform(5, 9, 100)))["target_min"] >= 5


def test_column_warnings():
    n = 200
    df = pd.DataFrame(
        {
            "mostly_nan": list(range(50)) + [np.nan] * 150,
            "const": ["k"] * n,
            "uid": [f"u{i}" for i in range(n)],
            "essay": [("long " * 20) + str(i) for i in range(n)],
            "ok": rng.normal(size=n),
            "y": rng.integers(0, 2, n),
        }
    )
    w = {(x["code"], x["column"]) for x in column_warnings(profile(df), target="y")}
    assert w == {
        ("high_missing", "mostly_nan"),
        ("constant", "const"),
        ("id_like", "uid"),
        ("text", "essay"),
    }


def test_leakage_hint():
    y = rng.normal(size=300)
    df = pd.DataFrame({"y": y, "copy": y * 3 + 1, "noise": rng.normal(size=300)})
    rep, info = profile(df), suggest_task(df["y"])
    assert [w["column"] for w in leakage_warnings(df, rep, "y", info)] == ["copy"]


# --- statistics against scipy -----------------------------------------------------------
@pytest.fixture
def cls_df():
    n = 800
    y = rng.choice(["a", "b", "c"], n)
    shift = pd.Series(y).map({"a": 0.0, "b": 1.0, "c": 2.0}).to_numpy()
    cat = np.where(rng.random(n) < 0.6, np.where(shift == 0, "x", "y"), rng.choice(list("xyz"), n))
    return pd.DataFrame(
        {"y": y, "num": rng.normal(size=n) + shift, "noise": rng.normal(size=n), "cat": cat}
    )


def _stats(df, target="y"):
    rep = profile(df)
    info = suggest_task(df[target])
    X, y, kinds = prepare(df, rep, target, info)
    rows = {r["column"]: r for r in bivariate(X, y, info, kinds, order=list(X.columns))["stats"]}
    return rows, X, y


def test_classification_statistics_match_scipy(cls_df):
    rows, X, y = _stats(cls_df)
    groups = [X["num"][y == c] for c in ("a", "b", "c")]
    assert rows["num"]["p_value"] == pytest.approx(sps.kruskal(*groups).pvalue)
    assert rows["num"]["effect"] == pytest.approx(eta_squared(X["num"], y))
    ss_b = sum(len(g) * (g.mean() - X["num"].mean()) ** 2 for g in groups)
    assert rows["num"]["effect"] == pytest.approx(ss_b / ((X["num"] - X["num"].mean()) ** 2).sum())
    table = pd.crosstab(X["cat"], y)
    assert rows["cat"]["p_value"] == pytest.approx(sps.chi2_contingency(table, correction=False)[1])
    assert rows["cat"]["effect"] == pytest.approx(cramers_v(X["cat"], y))
    assert rows["noise"]["p_value"] > 0.001 and rows["noise"]["effect"] < 0.02


def test_regression_statistics_match_scipy():
    n = 600
    x = rng.normal(size=n)
    g = rng.choice(list("abc"), n)
    y = x**3 + pd.Series(g).map({"a": 0, "b": 2, "c": 4}).to_numpy() + rng.normal(size=n)
    df = pd.DataFrame({"y": y, "x": x, "g": g})
    rows, X, yy = _stats(df)
    rho, p = sps.spearmanr(x, y)
    assert rows["x"]["effect"] == pytest.approx(rho) and rows["x"]["p_value"] == pytest.approx(p)
    assert rows["g"]["test"] == "kruskal"
    assert rows["g"]["p_value"] == pytest.approx(sps.kruskal(*[y[g == k] for k in "abc"]).pvalue)
    assert rows["g"]["effect"] == pytest.approx(eta_squared(yy, X["g"]))


def test_constant_numeric_feature_does_not_crash():
    df = pd.DataFrame(
        {"y": rng.normal(size=100), "c": [1.0] * 99 + [2.0], "x": rng.normal(size=100)}
    )
    _stats(df)  # constant-ish column; spearman can be NaN


# --- mutual information --------------------------------------------------------------------
def test_mi_ranks_informative_first_and_is_seeded(cls_df):
    rep, info = profile(cls_df), suggest_task(cls_df["y"])
    X, y, kinds = prepare(cls_df, rep, "y", info)
    a, b = association(X, y, info, kinds, seed=3), association(X, y, info, kinds, seed=3)
    assert a["ranking"] == b["ranking"]
    names = [r["column"] for r in a["ranking"]]
    assert names[-1] == "noise" and names[0] in ("num", "cat")


def test_high_cardinality_does_not_win_mi():
    n = 500
    df = pd.DataFrame(
        {
            "y": rng.integers(0, 2, n),
            "uid_like": [f"v{i % 400}" for i in range(n)],
            "x": rng.normal(size=n),
        }
    )
    rep, info = profile(df), suggest_task(df["y"])
    X, y, kinds = prepare(df, rep, "y", info)
    top = association(X, y, info, kinds)["ranking"][0]
    assert top["mi"] < 0.05


# --- insights -----------------------------------------------------------------------------------
def _rules(df, target):
    return {i["rule"] for i in run_eda(df, profile(df), target=target)["insights"]}


def test_each_insight_rule_fires():
    n = 1000
    y = rng.integers(0, 2, n)
    base = rng.normal(size=n)
    df = pd.DataFrame(
        {
            "y": y,
            "assoc": np.where(rng.random(n) < 0.9, y, 1 - y).astype(str),
            "skewed": np.exp(rng.normal(0, 2, n)),
            "base": base,
            "base_copy": base * 2,
            "levels": [f"L{i % 80}" for i in range(n)],
            "miss": np.where(
                y == 1, np.where(rng.random(n) < 0.6, np.nan, 1.0), rng.normal(size=n)
            ),
        }
    )
    got = _rules(df, "y")
    assert {
        "strong_association",
        "skewed_feature",
        "multicollinearity",
        "high_cardinality",
        "informative_missingness",
    } <= got


def test_imbalance_insight():
    df = pd.DataFrame({"y": [0] * 95 + [1] * 5, "x": rng.normal(size=100)})
    assert "imbalance" in _rules(df, "y")


def test_control_fixture_is_silent():
    n = 1000
    df = pd.DataFrame(
        {
            "y": rng.integers(0, 2, n),
            "a": rng.normal(size=n),
            "b": rng.normal(size=n),
            "c": rng.choice(list("xyz"), n),
        }
    )
    assert _rules(df, "y") == set()


def test_strong_association_message_names_the_statistic():
    df = pd.DataFrame({"churn": ["y", "n"] * 300, "contract": ["m", "o"] * 300})
    msg = run_eda(df, profile(df), target="churn")["insights"][0]["message"]
    assert "`contract`" in msg and "`churn`" in msg and "Cramér's V" in msg


# --- options, purity, report --------------------------------------------------------------------
def test_bivariate_off_has_no_bivariate_section(cls_df):
    e = run_eda(cls_df, profile(cls_df), target="y", bivariate_on=False)
    assert "bivariate" not in e and "association" not in e and "target" in e


def test_max_columns_and_sample_rows_respected(cls_df):
    e = run_eda(cls_df, profile(cls_df), target="y", max_columns=1, plot_sample_rows=100)
    assert len(e["bivariate"]["plots"]) == 1 and len(e["univariate"]) == 1
    assert len(e["bivariate"]["stats"]) == 3  # statistics still cover every feature
    box = next(iter(e["bivariate"]["plots"].values()))["box"]
    assert sum(len(t["y"]) for t in box["data"]) <= 100


def test_plots_follow_association_rank(cls_df):
    e = run_eda(cls_df, profile(cls_df), target="y", max_columns=1)
    assert list(e["bivariate"]["plots"]) == [e["association"]["ranking"][0]["column"]]


def test_target_eda_never_mutates_input(cls_df):
    before = cls_df.copy(deep=True)
    run_eda(cls_df, profile(cls_df), target="y")
    pd.testing.assert_frame_equal(cls_df, before)


def test_regression_target_section_has_log_view_only_when_non_negative():
    pos = pd.DataFrame({"y": rng.uniform(1, 100, 200), "x": rng.normal(size=200)})
    neg = pos.assign(y=pos["y"] - 50)
    assert "log_histogram" in run_eda(pos, profile(pos), target="y")["target"]["plots"]
    assert "log_histogram" not in run_eda(neg, profile(neg), target="y")["target"]["plots"]


def test_report_is_autoescaped():
    evil = "<script>alert(1)</script>"
    df = pd.DataFrame(
        {"y": ["a", "b"] * 100, evil: rng.normal(size=200), "k": ["<b>x</b>", "y"] * 100}
    )
    html = render_report(run_eda(df, profile(df), target="y"), title="<img src=x>", target="y")
    assert evil not in html and "<img src=x>" not in html and "<b>x</b>" not in html
    assert "&lt;script&gt;" in html
    assert "Key insights" in html or "Overview" in html
