"""Download the 5 demo/benchmark datasets into sample_data/ (PROJECT_SPECS.md §9).

    python -m scripts.download_datasets

Only fixed https sources are used and every file is checked against its expected row count.
"""

import io
import sys
import urllib.request
from pathlib import Path

import pandas as pd

OUT = Path(__file__).resolve().parent.parent / "sample_data"
MAX_BYTES = 30 << 20
UCI = "https://archive.ics.uci.edu/ml/machine-learning-databases"
ADULT_COLUMNS = [
    "age", "workclass", "fnlwgt", "education", "education_num", "marital_status", "occupation",
    "relationship", "race", "sex", "capital_gain", "capital_loss", "hours_per_week",
    "native_country", "income",
]  # fmt: skip


def fetch(url: str) -> bytes:
    if not url.startswith("https://"):
        raise ValueError(url)
    with urllib.request.urlopen(url, timeout=60) as r:  # noqa: S310  # nosec B310 (https only, fixed URLs)
        data = r.read(MAX_BYTES + 1)
    if len(data) > MAX_BYTES:
        raise ValueError(f"{url} is larger than {MAX_BYTES} bytes")
    return data


def raw_csv(url: str) -> bytes:
    return fetch(url)


def house_prices() -> bytes:
    df = pd.read_parquet(
        io.BytesIO(fetch("https://data.openml.org/datasets/0004/42165/dataset_42165.pq"))
    )
    return df.to_csv(index=False).encode()


def wine_quality() -> bytes:
    parts = []
    for kind in ("red", "white"):
        df = pd.read_csv(io.BytesIO(fetch(f"{UCI}/wine-quality/winequality-{kind}.csv")), sep=";")
        df.insert(0, "type", kind)
        parts.append(df)
    return pd.concat(parts, ignore_index=True).to_csv(index=False).encode()


def adult_income() -> bytes:
    kw = {"header": None, "names": ADULT_COLUMNS, "skipinitialspace": True}
    train = pd.read_csv(io.BytesIO(fetch(f"{UCI}/adult/adult.data")), **kw)
    test = pd.read_csv(io.BytesIO(fetch(f"{UCI}/adult/adult.test")), skiprows=1, **kw)
    test["income"] = test["income"].str.rstrip(".")  # the test file writes labels as ">50K."
    return pd.concat([train, test], ignore_index=True).to_csv(index=False).encode()


# file name -> (builder, expected rows, target column)
DATASETS = {
    "titanic.csv": (
        lambda: raw_csv("https://raw.githubusercontent.com/datasciencedojo/datasets/master/titanic.csv"),
        891, "Survived",
    ),
    "telco_churn.csv": (
        lambda: raw_csv(
            "https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/"
            "Telco-Customer-Churn.csv"
        ),
        7043, "Churn",
    ),
    "house_prices.csv": (house_prices, 1460, "SalePrice"),
    "wine_quality.csv": (wine_quality, 6497, "quality"),
    "adult_income.csv": (adult_income, 48842, "income"),
}  # fmt: skip


def main() -> int:
    OUT.mkdir(exist_ok=True)
    failed = 0
    for name, (build, rows, target) in DATASETS.items():
        try:
            data = build()
            df = pd.read_csv(io.BytesIO(data), dtype=str, keep_default_na=False)
            if len(df) != rows or target not in df.columns:
                raise ValueError(f"expected {rows} rows with column '{target}', got {df.shape}")
            (OUT / name).write_bytes(data)
            print(f"ok    {name:18} {len(df):>6} rows x {df.shape[1]} cols")
        except Exception as exc:
            failed += 1
            print(f"FAIL  {name}: {exc}", file=sys.stderr)
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
