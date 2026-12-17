from pathlib import Path

import pytest

from automl_forge.core.loaders import detect_format, read_table

SAMPLES = Path(__file__).resolve().parents[3] / "sample_data"
# file -> (rows, cols, target)
DEMO = {
    "titanic.csv": (891, 12, "Survived"),
    "telco_churn.csv": (7043, 21, "Churn"),
    "house_prices.csv": (1460, 81, "SalePrice"),
}


@pytest.mark.parametrize("name", DEMO)
def test_demo_dataset_parses(name):
    rows, cols, target = DEMO[name]
    path = SAMPLES / name
    df = read_table(path, detect_format(path, name), max_rows=1_000_000, max_cols=500)
    assert df.shape == (rows, cols)
    assert target in df.columns


def test_telco_total_charges_stays_text_for_the_cleaner():
    path = SAMPLES / "telco_churn.csv"
    df = read_table(path, "csv", max_rows=10_000, max_cols=50)
    assert df["TotalCharges"].dtype == object  # 11 blank " " values; the Cleaner coerces them
    assert df["tenure"].dtype.kind == "i"
    assert df["customerID"].is_unique


def test_titanic_missing_ages_are_nan():
    df = read_table(SAMPLES / "titanic.csv", "csv", max_rows=10_000, max_cols=50)
    assert df["Age"].dtype.kind == "f"
    assert df["Age"].isna().sum() == 177
