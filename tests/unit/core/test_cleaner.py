import json
import os

import numpy as np
import pandas as pd
import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st
from pydantic import ValidationError

from automl_forge.core.agents.cleaner import CleaningError, clean, save_cleaned
from automl_forge.core.export import escape_csv_formulas
from automl_forge.core.schemas import CleaningOptions, ColumnOverride
from automl_forge.core.transformers.datetime_features import datetime_parts

rng = np.random.default_rng(3)
N = 200


def base(**cols):
    d = {"y": rng.integers(0, 2, N), "x": rng.normal(size=N), "g": rng.choice(list("abc"), N)}
    return pd.DataFrame(d | cols)


def actions(r, action=None, column=None):
    return [
        a
        for a in r.audit
        if (action is None or a.action == action) and (column is None or a.column == column)
    ]


# --- per action: data effect + audit entry with the right decided_by ---
def test_normalize_missing_tokens():
    values = ["?"] * 30 + ["NA"] * 30 + [" "] * 20 + ["ok", "fine"] * 60
    r = clean(base(t=values), "y")
    assert r.df["t"].isna().sum() == 80
    (a,) = actions(r, "normalize_missing", "t")
    assert a.decided_by == "auto" and a.rows_affected == 80


def test_tokens_are_case_insensitive_and_custom():
    opts = CleaningOptions(missing_tokens=["unknown"])
    r = clean(base(t=["UNKNOWN", "a", "b", "c"] * 50), "y", opts)
    assert r.df["t"].isna().sum() == 50


def test_drop_rows_with_missing_target_is_system():
    df = base()
    df.loc[:9, "y"] = np.nan
    r = clean(df, "y")
    assert len(r.df) <= N - 10 and r.df["y"].notna().all()
    (a,) = actions(r, "drop_rows")
    assert a.decided_by == "system" and a.rows_affected == 10


def test_drop_duplicates():
    df = base()
    df = pd.concat([df, df.iloc[:20]], ignore_index=True)
    r = clean(df, "y")
    assert len(r.df) == N
    assert actions(r, "drop_duplicates")[0].rows_affected == 20


def test_coerce_numeric_text_keeps_numeric_meaning():
    vals = [f"{i}.5" for i in range(190)] + ["oops"] * 10
    r = clean(base(n=vals), "y")
    assert pd.api.types.is_float_dtype(r.df["n"]) and r.df["n"].isna().sum() == 10
    (a,) = actions(r, "coerce_numeric", "n")
    assert a.decided_by == "auto" and "95.0%" in a.reason
    assert r.column_types["n"] == "numeric"


def test_text_below_95_percent_stays_text():
    vals = [f"{i}.5" for i in range(150)] + ["oops"] * 50
    assert clean(base(n=vals), "y").df["n"].dtype == object


def test_infinity_text_becomes_missing():
    r = clean(base(n=[f"{i}.5" for i in range(199)] + ["inf"]), "y")
    assert np.isfinite(r.df["n"].dropna()).all()


def test_drop_constant_id_like_high_missing():
    r = clean(
        base(
            const=["k"] * N,
            uid=[f"u{i}" for i in range(N)],
            gone=[1.0] * 10 + [np.nan] * 190,
            sparse=list(range(60)) + [np.nan] * 140,
        ),
        "y",
    )
    dropped = {a.column: a.params["rule"] for a in actions(r, "drop_column")}
    assert dropped == {
        "const": "constant",
        "uid": "id_like",
        "gone": "constant",
        "sparse": "high_missing",
    }
    assert all(a.decided_by == "auto" for a in actions(r, "drop_column"))


def test_datetime_expands_to_parts():
    dates = pd.date_range("2019-01-01", periods=N, freq="10D")  # spans several years
    r = clean(base(when=dates.strftime("%Y-%m-%d")), "y")
    assert "when" not in r.df
    assert {"when_year", "when_month", "when_day", "when_dayofweek", "when_is_weekend"} <= set(r.df)
    assert r.df["when_is_weekend"].isin([0, 1]).all()
    assert actions(r, "datetime_features", "when")


def test_a_column_that_is_named_like_a_date_part_stays_as_it_is():
    when = pd.date_range("2023-01-01", periods=N).strftime("%Y-%m-%d")
    r = clean(base(when=when, when_month=np.arange(N) % 40), "y")
    assert r.df.columns.is_unique and list(r.df["when_month"]) == [i % 40 for i in range(N)]
    (a,) = actions(r, "datetime_features", "when")
    assert "when_day" in a.params["columns"] and "when_month" not in a.params["columns"]


def test_datetime_off_drops_the_column():
    r = clean(
        base(when=pd.date_range("2021-01-01", periods=N)),
        "y",
        CleaningOptions(datetime_features=False),
    )
    assert not [c for c in r.df if c.startswith("when")]
    assert actions(r, "drop_column", "when")


def test_datetime_parts_helper():
    s = pd.Series(pd.to_datetime(["2024-03-02 05:00", None, "2024-03-04 23:00"]), name="d")
    p = datetime_parts(s, ["year", "dayofweek", "is_weekend", "hour"])
    assert p["d_year"].tolist()[0] == 2024 and np.isnan(p["d_year"][1])
    assert p["d_is_weekend"][0] == 1 and p["d_is_weekend"][2] == 0 and p["d_hour"][2] == 23


def test_free_text_is_dropped_by_system():
    r = clean(base(essay=[("word " * 20) + str(i) for i in range(N)]), "y")
    assert "essay" not in r.df and actions(r, "drop_column", "essay")[0].decided_by == "system"


# --- toggles ---
@pytest.mark.parametrize(
    ("toggle", "frame", "present"),
    [
        ("drop_constant", lambda: base(const=["k"] * N), "const"),
        ("drop_id_like", lambda: base(uid=[f"u{i}" for i in range(N)]), "uid"),
        ("drop_high_missing", lambda: base(sp=list(range(60)) + [np.nan] * 140), "sp"),
    ],
)
def test_turning_a_drop_toggle_off_keeps_the_column(toggle, frame, present):
    r = clean(frame(), "y", CleaningOptions(**{toggle: False}))
    assert present in r.df and not actions(r, "drop_column", present)


def test_turning_off_duplicates_coercion_and_tokens():
    df = pd.concat(
        [base(n=[f"{i}.5" for i in range(N)], t=["?", "a"] * 100)] * 2, ignore_index=True
    )
    r = clean(
        df,
        "y",
        CleaningOptions(
            drop_duplicates=False, coerce_numeric_text=False, normalize_missing_tokens=False
        ),
    )
    assert len(r.df) == 2 * N and r.df["n"].dtype == object and (r.df["t"] == "?").any()
    assert not r.audit


def test_threshold_is_respected():
    col = list(range(100)) + [np.nan] * 100  # 50% missing
    assert "m" in clean(base(m=col), "y").df
    assert "m" not in clean(base(m=col), "y", CleaningOptions(high_missing_threshold=0.4)).df


# --- overrides ---
def test_overrides_are_applied_first_and_marked_user():
    r = clean(base(flag=[0, 1] * 100), "y", overrides={"flag": ColumnOverride(type="categorical")})
    assert r.audit[0].action == "set_type" and r.audit[0].decided_by == "user"
    assert r.df["flag"].dtype == object and r.column_types["flag"] == "categorical"


def test_exclude_override_drops_the_column():
    r = clean(
        base(junk=rng.normal(size=N)), "y", overrides={"junk": ColumnOverride(type="exclude")}
    )
    assert "junk" not in r.df and actions(r, "drop_column", "junk")[0].decided_by == "user"


def test_override_protects_from_rules_and_says_so():
    r = clean(
        base(const=["k"] * N, uid=[f"u{i}" for i in range(N)], sp=list(range(10)) + [np.nan] * 190),
        "y",
        overrides={c: ColumnOverride(imputation="most_frequent") for c in ("const", "uid", "sp")},
    )
    assert {"const", "uid", "sp"} <= set(r.df)
    kept = actions(r, "keep_column")
    assert {a.column for a in kept} == {"const", "uid", "sp"}
    assert all(a.decided_by == "user" and "user override" in a.reason for a in kept)


def test_forced_numeric_type_parses_text():
    r = clean(
        base(n=["1", "2", "x"] * 66 + ["1", "2"]),
        "y",
        overrides={"n": ColumnOverride(type="numeric")},
    )
    assert pd.api.types.is_numeric_dtype(r.df["n"]) and r.column_types["n"] == "numeric"


def test_target_cannot_be_overridden():
    with pytest.raises(CleaningError, match="V-11"):
        clean(base(), "y", overrides={"y": ColumnOverride(type="numeric")})


# --- errors, purity, outputs ---
def test_errors():
    with pytest.raises(CleaningError, match="not found"):
        clean(base(), "nope")
    with pytest.raises(CleaningError, match="No feature"):
        clean(pd.DataFrame({"y": [0, 1] * 50, "c": ["k"] * 100}), "y")
    with pytest.raises(CleaningError, match="No rows"):
        clean(pd.DataFrame({"y": [np.nan] * 50, "x": range(50)}), "y")


def test_input_is_never_mutated():
    df = base(t=["?", "a"] * 100, n=[f"{i}.5" for i in range(N)])
    before = df.copy(deep=True)
    clean(df, "y")
    pd.testing.assert_frame_equal(df, before)


def test_option_validation():
    with pytest.raises(ValidationError):
        CleaningOptions(high_missing_threshold=0.1)
    with pytest.raises(ValidationError):
        CleaningOptions(missing_tokens=["x" * 21])
    with pytest.raises(ValidationError):
        CleaningOptions(missing_tokens=["a"] * 21)
    with pytest.raises(ValidationError):
        CleaningOptions(nonsense=True)
    with pytest.raises(ValidationError):
        ColumnOverride(type="weird")


def test_csv_output_is_formula_escaped(tmp_path):
    evil = ['=HYPERLINK("http://evil")', "+1+1", "@SUM(A1)", "-2+3", "ok"]
    df = pd.DataFrame({"y": [0, 1] * 10, "x": evil * 4, "n": [-5.0, 1.0] * 10})
    r = clean(df, "y")
    paths = save_cleaned(r, tmp_path)
    csv = paths["cleaned.csv"].read_text(encoding="utf-8")
    assert "'=HYPERLINK" in csv and "'+1+1" in csv and "'@SUM" in csv and "'-2+3" in csv
    assert "-5.0" in csv and "'-5.0" not in csv  # numbers are not escaped
    assert json.loads(paths["audit.json"].read_text(encoding="utf-8")) is not None
    assert pd.read_parquet(paths["cleaned.parquet"]).shape == r.df.shape


def test_escape_leaves_input_alone():
    df = pd.DataFrame({"a": ["=1"]})
    assert escape_csv_formulas(df)["a"][0] == "'=1" and df["a"][0] == "=1"


# --- property tests ---
cell_text = st.sampled_from(["a", "b", "c", "?", "NA", " ", "-", "1.5", "2", "x"])


@st.composite
def frames(draw):
    n = draw(st.integers(5, 40))
    cols = {
        "y": draw(st.lists(st.one_of(st.integers(0, 2), st.none()), min_size=n, max_size=n)),
        "num": draw(
            st.lists(
                st.one_of(st.floats(-1e6, 1e6, allow_nan=False), st.none()), min_size=n, max_size=n
            )
        ),
        "txt": draw(st.lists(cell_text, min_size=n, max_size=n)),
        "txt2": draw(st.lists(st.one_of(cell_text, st.none()), min_size=n, max_size=n)),
        "const": [draw(st.sampled_from(["k", "z"]))] * n,
        "idx": list(range(n)),
    }
    if draw(st.booleans()):
        cols["when"] = [f"2020-01-{1 + i % 28:02d}" for i in range(n)]
    df = pd.DataFrame(cols)
    return pd.concat([df, df.iloc[: draw(st.integers(0, 3))]], ignore_index=True)


options = st.builds(
    CleaningOptions,
    drop_duplicates=st.booleans(),
    normalize_missing_tokens=st.booleans(),
    coerce_numeric_text=st.booleans(),
    drop_constant=st.booleans(),
    drop_id_like=st.booleans(),
    drop_high_missing=st.booleans(),
    high_missing_threshold=st.floats(0.3, 0.95),
    datetime_features=st.booleans(),
)
PROP = settings(
    max_examples=int(os.environ.get("HYPOTHESIS_EXAMPLES", 60)),
    deadline=None,
    suppress_health_check=[HealthCheck.too_slow],
)


def _try(df, opts):
    try:
        return clean(df, "y", opts)
    except CleaningError:
        return None


@PROP
@given(frames(), options)
def test_property_rows_target_and_audit(df, opts):
    r = _try(df, opts)
    if r is None:
        return
    assert len(r.df) <= len(df)
    assert r.df["y"].notna().all()
    logged = {a.column for a in r.audit}
    for c in df.columns:
        if c == "y":
            continue
        if c not in r.df.columns:  # dropped or expanded: must be explained
            assert c in logged, c
        elif not df[c].reset_index(drop=True).equals(r.df[c]) and len(r.df) == len(df):
            assert c in logged, c
    for a in r.audit:
        assert a.decided_by in ("user", "auto", "system") and a.reason


@PROP
@given(frames(), options)
def test_property_idempotent(df, opts):
    r = _try(df, opts)
    if r is None:
        return
    r2 = clean(r.df, "y", opts)
    pd.testing.assert_frame_equal(r.df, r2.df)
    assert not r2.audit or all(a.action == "keep_column" for a in r2.audit)
