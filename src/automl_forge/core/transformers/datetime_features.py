"""Datetime column -> numeric parts. Stateless, so it is safe before the train/test split."""

from collections.abc import Sequence

import pandas as pd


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
