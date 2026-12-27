"""Category values as text, so a "missing" level can join numeric codes such as day of week."""

from typing import Any

import numpy as np
import pandas as pd


def _text(v: Any) -> Any:
    if pd.isna(v):
        return np.nan
    if isinstance(v, float | np.floating) and float(v).is_integer():
        v = int(v)  # a gap turns 2 into 2.0: both must be the same level when predicting
    return str(v)


def category_text(X: Any) -> pd.DataFrame:
    df = pd.DataFrame(X)
    return df.astype(object).apply(lambda s: s.map(_text)).astype(object)
