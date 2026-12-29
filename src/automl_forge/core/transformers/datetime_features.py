"""Datetime column -> numeric parts. Stateless, so it is safe before the train/test split."""

import warnings
from collections.abc import Sequence

import pandas as pd
from pandas.tseries.api import guess_datetime_format


def parse_datetimes(s: pd.Series, fmt: str | None = None) -> pd.Series:
    """Text (or dates) to UTC times; a value that does not fit becomes missing."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # pandas warns when it has to guess value by value
        out = pd.to_datetime(s, format=fmt, errors="coerce", utc=True)
        if fmt and out.isna().any():  # 2024-01-31 reads one way only, so it is fine anywhere
            out = out.fillna(pd.to_datetime(s, format="ISO8601", errors="coerce", utc=True))
    return out


def datetime_format(s: pd.Series) -> str | None:
    """The format of a text column. Its first value cannot tell 05/02 from 02/05, so the reading
    that fits more of the column wins (month first on a tie, like pandas)."""
    first = next((v for v in s if isinstance(v, str)), "")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # "2024-01-31 is not day first": it only is a guess
        guesses = [guess_datetime_format(first, dayfirst=d) for d in (False, True)]
    fits = {f: int(parse_datetimes(s, f).notna().sum()) for f in guesses if f}
    return max(fits, key=lambda f: fits[f], default=None)


def datetime_parts(s: pd.Series, parts: Sequence[str]) -> pd.DataFrame:
    """`s` must be datetime64 (any tz). Columns are named `<name>_<part>`; NaT stays missing."""
    dt = s.dt
    available = {
        "year": dt.year,
        "month": dt.month,
        "day": dt.day,
        "dayofweek": dt.dayofweek,
        "is_weekend": (dt.dayofweek >= 5).astype("float64").where(s.notna()),
        "hour": dt.hour,
    }
    out = {}
    for p in parts:
        col = available[p].astype("float64")
        out[f"{s.name}_{p}"] = col.astype("int64") if col.notna().all() else col
    return pd.DataFrame(out, index=s.index)
