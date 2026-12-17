"""Safe file output for user data."""

from pathlib import Path

import pandas as pd

_FORMULA_START = ("=", "+", "-", "@", "\t", "\r")


def escape_csv_formulas(df: pd.DataFrame) -> pd.DataFrame:
    """Prefix text cells that a spreadsheet would run as a formula with `'` (S-OUT-1).

    Numbers are left alone, so `-5` stays a number. Column names are escaped as well.
    """

    def fix(v: object) -> object:
        return "'" + v if isinstance(v, str) and v.startswith(_FORMULA_START) else v

    out = df.copy()
    for c in out.columns:
        if out[c].dtype == object:
            out[c] = out[c].map(fix)
    out.columns = [fix(c) if isinstance(c, str) else c for c in out.columns]
    return out


def write_csv_safe(df: pd.DataFrame, path: Path) -> None:
    escape_csv_formulas(df).to_csv(path, index=False, encoding="utf-8")
