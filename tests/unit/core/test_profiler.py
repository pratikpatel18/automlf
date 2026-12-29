import numpy as np
import pandas as pd
import pytest
from scipy import stats as sps

from automl_forge.core.agents.profiler import (
    ProfileError,
    datetime_stats,
    infer_type,
    profile,
    typed_series,
)

N = 200
rng = np.random.default_rng(0)
CASES = {
    "constant": pd.Series(["a"] * N),
    "constant_all_nan": pd.Series([np.nan] * N),
    "bool_01": pd.Series([0, 1] * (N // 2)),
    "bool_yes_no": pd.Series(["Yes", "no"] * (N // 2)),
    "bool_dtype": pd.Series([True, False] * (N // 2)),
    "two_levels_not_bool": pd.Series(["red", "blue"] * (N // 2)),
    "datetime_dtype": pd.Series(pd.date_range("2020-01-01", periods=N)),
    "datetime_text": pd.Series(pd.date_range("2020-01-01", periods=N).strftime("%Y-%m-%d")),
    "years_as_text": pd.Series([str(1990 + i % 30) for i in range(N)]),
    "id_text": pd.Series([f"cust-{i}" for i in range(N)]),
    "id_int_by_name": pd.Series(rng.permutation(N), name="customer_no"),
    "id_int_monotonic": pd.Series(np.arange(N) * 3, name="x"),
    "int_not_id": pd.Series(rng.permutation(N), name="age"),
    "float_never_id": pd.Series(rng.normal(size=N), name="id"),
    "text": pd.Series([("word " * 20) + str(i) for i in range(N)]),
    "numeric_text": pd.Series([str(i * 1.5) for i in range(N)]),
    "numeric_few": pd.Series([1, 2, 3, 4, 5] * (N // 5)),
    "numeric_many": pd.Series(rng.integers(0, 50, N)),
    "categorical": pd.Series(rng.choice(list("abcde"), N)),
}
EXPECTED = {
    "constant": "constant",
    "constant_all_nan": "constant",
    "bool_01": "boolean",
    "bool_yes_no": "boolean",
    "bool_dtype": "boolean",
    "two_levels_not_bool": "categorical",
    "datetime_dtype": "datetime",
    "datetime_text": "datetime",
    "years_as_text": "numeric",
    "id_text": "id_like",
    "id_int_by_name": "id_like",
    "id_int_monotonic": "id_like",
    "int_not_id": "numeric",
    "float_never_id": "numeric",
    "text": "text",
    "numeric_text": "numeric",
    "numeric_few": "categorical",
    "numeric_many": "numeric",
    "categorical": "categorical",
}


@pytest.mark.parametrize("case", CASES)
def test_type_rule(case):
    assert infer_type(CASES[case]) == EXPECTED[case]


def test_constant_wins_over_everything():
    assert infer_type(pd.Series([1] * N, name="id")) == "constant"


def test_tokens_do_not_break_numeric_inference():
    s = pd.Series([f"{i}.5" for i in range(100)] + ["?", "NA", " ", "-"] * 5)
    assert profile(pd.DataFrame({"x": s}))["columns"][0]["inferred_type"] == "numeric"


def test_numeric_stats_match_pandas_and_scipy():
    x = np.r_[rng.normal(10, 3, 998), 500.0, -400.0]
    c = profile(pd.DataFrame({"x": x}))["columns"][0]["stats"]
    s = pd.Series(x)
    assert c["mean"] == pytest.approx(s.mean())
    assert c["std"] == pytest.approx(s.std())
    assert c["q1"] == pytest.approx(s.quantile(0.25))
    assert c["skew"] == pytest.approx(sps.skew(x, bias=False))
    assert c["kurtosis"] == pytest.approx(sps.kurtosis(x, bias=False))
    q1, q3 = s.quantile([0.25, 0.75])
    expected = ((s < q1 - 1.5 * (q3 - q1)) | (s > q3 + 1.5 * (q3 - q1))).mean()
    assert c["outlier_pct"] == pytest.approx(expected)
    assert sum(c["hist_counts"]) == 1000


def test_categorical_top_and_rare():
    s = pd.Series(["a"] * 600 + ["b"] * 395 + list("cdefg"))
    st = profile(pd.DataFrame({"c": s}))["columns"][0]["stats"]
    assert st["top"][0] == ["a", 600]
    assert st["n_levels"] == 7
    assert st["n_rare_levels"] == 5  # each of c..g is 0.1% of rows


def test_day_first_dates_are_read_by_the_whole_column_not_by_the_first_value():
    days = pd.Series(pd.date_range("2024-02-05", periods=60, freq="7D"))
    s = days.dt.strftime("%d/%m/%Y")  # the first one, 05/02/2024, also reads as 2 May
    assert infer_type(s) == "datetime"
    assert typed_series(s, "datetime").dt.tz_localize(None).tolist() == days.tolist()
    us = typed_series(days.dt.strftime("%m/%d/%Y"), "datetime")
    assert us.dt.tz_localize(None).tolist() == days.tolist()


def test_datetime_stats():
    df = pd.DataFrame({"d": pd.date_range("2020-01-01", periods=90, freq="D")})
    c = profile(df)["columns"][0]
    assert c["inferred_type"] == "datetime"
    assert c["stats"]["period"] == "M"
    assert sum(n for _, n in c["stats"]["counts"]) == 90


def test_datetime_stats_handle_dates_centuries_apart():
    st = datetime_stats(pd.Series(["1700-01-01", "2020-06-01", "1999-03-04"] * 5))  # 320 years
    assert st["period"] == "Y" and sum(n for _, n in st["counts"]) == 15


def test_dataset_facts():
    df = pd.DataFrame({"a": [1, 1, 2, np.nan], "b": ["x", "x", "y", "?"]})
    p = profile(df)
    assert p["dataset"]["duplicate_rows"] == 1
    assert p["dataset"]["missing_pct"] == pytest.approx(2 / 8)  # NaN and the "?" token
    assert p["n_rows"] == 4 and p["n_cols"] == 2


@pytest.mark.parametrize("df", [pd.DataFrame(), pd.DataFrame({"a": []})])
def test_empty_frame_is_a_clear_error(df):
    with pytest.raises(ProfileError):
        profile(df)


def test_one_row_and_all_nan_column_do_not_crash():
    p = profile(pd.DataFrame({"a": [1.0], "b": [np.nan]}))
    assert [c["inferred_type"] for c in p["columns"]] == ["constant", "constant"]
    assert p["columns"][1]["missing_pct"] == 1.0


def test_profile_never_mutates_input():
    df = pd.DataFrame(
        {"a": ["1", "2", "?"] * 50, "b": pd.date_range("2020", periods=150).astype(str)}
    )
    before = df.copy(deep=True)
    profile(df)
    pd.testing.assert_frame_equal(df, before)


def test_light_profile_types_match_full_profile():
    n = 5000
    df = pd.DataFrame(
        {
            "id": np.arange(n),
            "x": rng.normal(size=n),
            "c": rng.choice(list("abcd"), n),
            "d": pd.date_range("2020", periods=n, freq="h").astype(str),
        }
    )
    full = {c["name"]: c["inferred_type"] for c in profile(df, sample_rows=n)["columns"]}
    light = {c["name"]: c["inferred_type"] for c in profile(df, sample_rows=500)["columns"]}
    assert light == full


def test_demo_datasets_types():
    from pathlib import Path

    root = Path(__file__).resolve().parents[3] / "sample_data"
    read = lambda f: pd.read_csv(root / f, keep_default_na=False, na_values=[""])  # noqa: E731
    types = lambda f: {c["name"]: c["inferred_type"] for c in profile(read(f))["columns"]}  # noqa: E731
    telco = types("telco_churn.csv")
    assert telco["customerID"] == "id_like"
    assert telco["TotalCharges"] == "numeric"  # text with 11 blanks
    assert telco["tenure"] == "numeric"
    assert telco["Churn"] == "boolean"
    assert telco["Contract"] == "categorical"
    titanic = types("titanic.csv")
    assert titanic["PassengerId"] == "id_like"
    assert titanic["Age"] == "numeric"
    assert titanic["Sex"] == "categorical"
    assert types("house_prices.csv")["Id"] == "id_like"
