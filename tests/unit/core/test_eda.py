import json

import numpy as np
import pandas as pd
import pytest
from scipy.stats import chi2_contingency

from automl_forge.core.agents.profiler import profile
from automl_forge.core.eda import run_eda
from automl_forge.core.eda.correlations import cramers_v

rng = np.random.default_rng(1)


@pytest.fixture
def df():
    n = 600
    a = rng.normal(size=n)
    out = pd.DataFrame(
        {
            "a": a,
            "a_copy": a * 2 + 1,  # |r| = 1 with a
            "b": rng.normal(size=n),
            "city": rng.choice(list("xyz"), n),
            "city2": None,
            "when": pd.date_range("2021-01-01", periods=n, freq="D"),
        }
    )
    out.loc[rng.choice(n, 100, replace=False), ["b", "city"]] = np.nan  # co-missing
    out["city2"] = out["city"]  # identical categorical -> Cramér's V ~ 1
    return out


def test_eda_parts_present_and_json_serialisable(df):
    e = run_eda(df, profile(df))
    assert set(e) == {"overview", "univariate", "missing", "correlations", "warnings", "insights"}
    json.dumps(e)  # plotly specs and stats must be plain JSON
    assert set(e["univariate"]["a"]) == {"histogram", "box"}
    assert "bar" in e["univariate"]["city"]
    assert "counts" in e["univariate"]["when"]
    assert e["overview"]["n_rows"] == 600


def test_never_mutates_input(df):
    before = df.copy(deep=True)
    run_eda(df, profile(df))
    pd.testing.assert_frame_equal(df, before)


def test_missingness_finds_co_missing(df):
    m = run_eda(df, profile(df))["missing"]
    assert {c["name"] for c in m["columns"]} == {"b", "city", "city2"}
    pairs = {(r["a"], r["b"]): r["corr"] for r in m["co_missing"]}
    assert pairs[("b", "city")] == pytest.approx(1.0)


def test_no_missing_gives_empty_section():
    d = pd.DataFrame({"x": range(50), "y": rng.normal(size=50)})
    m = run_eda(d, profile(d))["missing"]
    assert m["columns"] == [] and m["plots"] == {}


def test_high_correlation_pairs(df):
    c = run_eda(df, profile(df))["correlations"]
    found = {(r["a"], r["b"], r["method"]) for r in c["high_pairs"]}
    assert ("a", "a_copy", "pearson") in found
    assert ("a", "a_copy", "spearman") in found
    assert ("city", "city2", "cramers_v") in found
    assert not any("b" in (r["a"], r["b"]) and r["method"] == "pearson" for r in c["high_pairs"])


def test_cramers_v_matches_scipy_reference():
    a = pd.Series(rng.choice(list("abc"), 500))
    b = pd.Series(np.where(rng.random(500) < 0.5, a, rng.choice(list("abc"), 500)))
    table = pd.crosstab(a, b)
    chi2 = chi2_contingency(table, correction=False)[0]
    n, (r, k) = table.to_numpy().sum(), table.shape
    plain = np.sqrt(chi2 / n / min(r - 1, k - 1))
    corrected = cramers_v(a, b)
    assert 0 < corrected <= plain + 1e-9  # bias correction only shrinks V
    assert corrected == pytest.approx(plain, abs=0.05)


def test_cramers_v_independent_is_near_zero():
    a, b = pd.Series(rng.choice(list("abc"), 2000)), pd.Series(rng.choice(list("xy"), 2000))
    assert cramers_v(a, b) < 0.05


def test_max_columns_limits_detailed_plots(df):
    e = run_eda(df, profile(df), max_columns=2)
    assert len(e["univariate"]) <= 2
    assert len(e["correlations"]["plots"]["pearson"]["data"][0]["x"]) <= 2
