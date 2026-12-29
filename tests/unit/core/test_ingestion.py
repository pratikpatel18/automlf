import numpy as np
import pandas as pd
import pytest

from automl_forge.core.agents.ingestion import ingest
from automl_forge.core.agents.profiler import light_profile


@pytest.fixture
def df():
    rng = np.random.default_rng(0)
    return pd.DataFrame(
        {
            "id": np.arange(1000, dtype="int64"),
            "x": rng.normal(size=1000),
            "city": rng.choice(["a", "b", "c"], 1000),
            "y": np.r_[np.zeros(900, dtype="int64"), np.ones(100, dtype="int64")],
        }
    )


def test_exclude_columns_audited_as_user(df):
    out, audit = ingest(df, target="y", exclude_columns=["city", "city"])
    assert "city" not in out.columns
    entries = [a for a in audit if a.action == "exclude_column"]
    assert [(a.column, a.decided_by) for a in entries] == [("city", "user")]


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"target": "nope"}, "not found"),
        ({"target": "y", "exclude_columns": ["ghost"]}, "unknown"),
        ({"target": "y", "exclude_columns": ["y"]}, "cannot be excluded"),
        ({"target": "y", "max_rows": 10}, "limits"),
        ({"target": "y", "max_cols": 2}, "limits"),
    ],
)
def test_invalid_requests(df, kwargs, match):
    with pytest.raises(ValueError, match=match):
        ingest(df, **kwargs)


def test_random_sample_is_seeded(df):
    a, _ = ingest(df, target="y", sample_rows=200, seed=1)
    b, _ = ingest(df, target="y", sample_rows=200, seed=1)
    c, _ = ingest(df, target="y", sample_rows=200, seed=2)
    assert len(a) == 200
    pd.testing.assert_frame_equal(a, b)
    assert not a["id"].equals(c["id"])


def test_stratified_sample_keeps_class_ratio_and_rare_classes(df):
    out, audit = ingest(df, target="y", sample_rows=200, stratify=True)
    assert abs(len(out) - 200) <= 2
    assert abs(out["y"].mean() - 0.1) < 0.02
    sample = next(a for a in audit if a.action == "sample_rows")
    assert sample.decided_by == "user"
    assert sample.rows_affected == 1000 - len(out)


def test_a_stratified_sample_keeps_a_rare_class_trainable(df):
    """100 rows of class 1 and one of class 7: their share of 50 rows would be 5 and 0."""
    df.loc[0, "y"] = 7
    out, _ = ingest(df, target="y", sample_rows=50, stratify=True)
    assert out["y"].value_counts().to_dict() == {0: 45, 1: 20, 7: 1}


def test_no_sampling_when_dataset_is_small(df):
    out, audit = ingest(df, target="y", sample_rows=5000)
    assert len(out) == 1000
    assert not any(a.action == "sample_rows" for a in audit)


def test_integers_downcast_floats_untouched_input_unchanged(df):
    before = df.dtypes.to_dict()
    out, audit = ingest(df, target="y")
    assert out["id"].dtype == np.dtype("int16")
    assert out["y"].dtype == np.dtype("int8")
    assert out["x"].dtype == np.dtype("float64")
    assert df.dtypes.to_dict() == before
    assert [a.action for a in audit] == ["downcast"]
    assert audit[0].decided_by == "system"


def test_light_profile(df):
    df.loc[:99, "x"] = np.nan
    schema, summary = light_profile(df, sample_rows=500)
    by_name = {c["name"]: c for c in schema}
    assert by_name["x"]["n_missing"] == 100  # counted on all rows
    assert by_name["city"]["n_unique"] == 3
    assert summary["n_rows"] == 1000
    assert summary["sampled_rows"] == 500
    col = next(c for c in summary["columns"] if c["name"] == "x")
    assert col["missing_pct"] == 0.1
