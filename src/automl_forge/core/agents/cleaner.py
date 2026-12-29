"""Cleaner agent (AGENTS.md §4): stateless, runs before the split.

Every change is explained by an `AuditEntry`. Rules repeat until nothing changes, because one
rule can create work for another (dropping a column can make rows duplicates; dropping rows can
make a column constant). That fixpoint is what makes `clean` idempotent.
"""

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd

from automl_forge.core.agents.profiler import infer_type
from automl_forge.core.context import AuditEntry
from automl_forge.core.export import write_csv_safe
from automl_forge.core.schemas import CleaningOptions, ColumnOverride
from automl_forge.core.transformers.category_text import category_text
from automl_forge.core.transformers.datetime_features import (
    datetime_format,
    datetime_parts,
    parse_datetimes,
)

MAX_PASSES = 5
STAGE = "clean"
By = Literal["user", "auto", "system"]


class CleaningError(ValueError):
    """The data cannot be cleaned into something trainable."""


@dataclass
class CleanResult:
    df: pd.DataFrame
    audit: list[AuditEntry]
    column_types: dict[str, str]  # feature columns only: numeric | categorical | boolean
    shape_before: tuple[int, int]
    shape_after: tuple[int, int]


def _parse_numbers(s: pd.Series) -> pd.Series:
    return pd.to_numeric(s, errors="coerce").replace([np.inf, -np.inf], np.nan)


class _Cleaner:
    def __init__(
        self,
        df: pd.DataFrame,
        target: str,
        options: CleaningOptions,
        overrides: dict[str, ColumnOverride],
    ):
        self.df, self.target, self.o = df.copy(), target, options
        self.protected = set(overrides)
        self.forced = {c: v.type for c, v in overrides.items() if v.type and v.type != "exclude"}
        self.overrides = overrides
        self.audit: list[AuditEntry] = []
        self.date_formats: dict[str, str | None] = {}
        self._kept_logged: set[tuple[str, str]] = set()

    def log(
        self,
        action: str,
        column: str | None,
        by: By,
        reason: str,
        params: dict[str, Any] | None = None,
        rows: int | None = None,
    ) -> None:
        self.audit.append(AuditEntry(STAGE, action, column, by, reason, params or {}, rows))

    def drop(self, column: str, by: By, reason: str, rule: str) -> None:
        self.df = self.df.drop(columns=column)
        self.log("drop_column", column, by, reason, {"rule": rule})

    def protect(self, column: str, rule: str, reason: str) -> bool:
        """True if a user override shields `column` from `rule` (logged once)."""
        if column not in self.protected:
            return False
        if (column, rule) not in self._kept_logged:
            self._kept_logged.add((column, rule))
            self.log(
                "keep_column",
                column,
                "user",
                f"Kept: user override (would drop: {reason})",
                {"rule": rule},
            )
        return True

    # 1 ---------------------------------------------------------------------------------
    def apply_overrides(self) -> None:
        for col, ov in self.overrides.items():
            if col not in self.df.columns or col == self.target or ov.type is None:
                continue
            if ov.type == "exclude":
                self.drop(col, "user", "Column override: exclude", "user_exclude")
                continue
            s = self.df[col]
            if ov.type == "numeric":
                new = _parse_numbers(s)
                lost = int(new.isna().sum() - s.isna().sum())
                self.df[col] = new
            elif ov.type == "categorical":
                if pd.api.types.is_datetime64_any_dtype(s):
                    s = s.astype(str).where(s.notna())
                self.df[col] = category_text(s.to_frame())[col]  # predict.py does the same
                lost = 0
            elif ov.type == "datetime":
                new = self.times(col)
                lost = int(new.isna().sum() - s.isna().sum())
                self.df[col] = new
            else:
                lost = 0
            self.log(
                "set_type",
                col,
                "user",
                f"Column override: {ov.type}",
                {"to": ov.type, "unparsable": lost},
            )

    # 2 ---------------------------------------------------------------------------------
    def normalize_tokens(self) -> None:
        tokens = {t.strip().lower() for t in self.o.missing_tokens}
        for c in self.df.columns:
            s = self.df[c]
            if s.dtype != object:
                continue
            hit = s.map(lambda v: isinstance(v, str) and v.strip().lower() in tokens).astype(bool)
            n = int(hit.sum())
            if n:
                examples = sorted({s[hit].iloc[i].strip() or "blank" for i in range(min(n, 50))})[
                    :3
                ]
                self.df[c] = s.mask(hit)
                self.log(
                    "normalize_missing",
                    c,
                    "auto",
                    f"{n} placeholder values ({', '.join(examples)}) → missing",
                    {"examples": examples},
                    n,
                )

    # 3 ---------------------------------------------------------------------------------
    def drop_missing_target(self) -> None:
        bad = self.df[self.target].isna()
        n = int(bad.sum())
        if n:
            self.df = self.df[~bad]
            self.log("drop_rows", self.target, "system", f"{n} rows had no target", {}, n)
        if self.df.empty:
            raise CleaningError("No rows are left after dropping rows without a target.")

    # 4 ---------------------------------------------------------------------------------
    def drop_duplicates(self) -> None:
        dup = self.df.duplicated()
        n = int(dup.sum())
        if n:
            self.df = self.df[~dup]
            self.log("drop_duplicates", None, "auto", f"Removed {n} duplicate rows", {}, n)

    # 5 ---------------------------------------------------------------------------------
    def coerce_numeric(self) -> None:
        for c in self.df.columns:
            s = self.df[c]
            if s.dtype != object or self.forced.get(c, "numeric") != "numeric":
                continue
            nn = s.dropna()
            if nn.empty:
                continue
            parsed = _parse_numbers(s)
            ok = int(parsed.notna().sum())
            if ok / len(nn) >= 0.95:
                lost = len(nn) - ok
                self.df[c] = parsed
                self.log(
                    "coerce_numeric",
                    c,
                    "auto",
                    f"{ok / len(nn):.1%} of values parse as numbers"
                    + (f"; {lost} others → missing" if lost else ""),
                    {"unparsable": lost},
                    lost,
                )

    # 6-8 -------------------------------------------------------------------------------
    def drop_by_rules(self) -> None:
        thr = self.o.high_missing_threshold
        for c in [c for c in self.df.columns if c != self.target]:
            s = self.df[c]
            if self.o.drop_constant and s.nunique() <= 1:
                rule, reason = "constant", "Only one distinct value"
            elif self.o.drop_id_like and infer_type(s) == "id_like":
                rule, reason = "id_like", "ID-like: unique for every row"
            elif self.o.drop_high_missing and s.isna().mean() > thr:
                rule, reason = "high_missing", f"{s.isna().mean():.0%} missing > {thr:.0%}"
            else:
                continue
            if not self.protect(c, rule, reason):
                self.drop(c, "auto", reason, rule)

    # 9 ---------------------------------------------------------------------------------
    def times(self, col: str) -> pd.Series:
        """The column as UTC times. The format is kept, because predict.py would guess it again
        from the first of its own rows and could swap day and month."""
        s = self.df[col]
        if not pd.api.types.is_datetime64_any_dtype(s):
            s = category_text(s.to_frame())[col]  # 20240131 with a gap is 20240131.0
            self.date_formats[col] = datetime_format(s)
        return parse_datetimes(s, self.date_formats.get(col))

    def datetimes(self) -> None:
        for c in [c for c in self.df.columns if c != self.target]:
            s = self.df[c]
            is_dt = pd.api.types.is_datetime64_any_dtype(s) or (
                s.dtype == object and infer_type(s) == "datetime"
            )
            if not is_dt:
                continue
            forced = self.forced.get(c) == "datetime"
            if not self.o.datetime_features and not forced:
                self.drop(c, "auto", "datetime_features is off", "datetime_off")
                continue
            parts = datetime_parts(self.times(c), self.o.datetime_parts)
            # the table may have a `<name>_month` of its own: that one stays
            parts = parts.drop(columns=parts.columns.intersection(self.df.columns))
            if self.o.drop_constant:  # a part that never varies carries no information
                parts = parts.loc[:, parts.nunique() > 1]
            at = self.df.columns.get_loc(c)
            self.df = pd.concat([self.df.drop(columns=c), parts], axis=1)
            by: By = "user" if forced else "auto"
            self.log(
                "datetime_features",
                c,
                by,
                f"→ {parts.shape[1]} features",
                {
                    "columns": list(parts.columns),
                    "position": int(at),
                    "format": self.date_formats.get(c),
                },
            )

    # 10 --------------------------------------------------------------------------------
    def drop_text(self) -> None:
        for c in [c for c in self.df.columns if c != self.target]:
            if self.df[c].dtype == object and infer_type(self.df[c]) == "text":
                reason = "Free text is not supported in v1"
                if not self.protect(c, "text", reason):
                    self.drop(c, "system", reason, "text")

    def run(self) -> None:
        self.apply_overrides()
        for _ in range(MAX_PASSES):
            before = len(self.audit)
            if self.o.normalize_missing_tokens:
                self.normalize_tokens()
            self.drop_missing_target()
            if self.o.drop_duplicates:
                self.drop_duplicates()
            if self.o.coerce_numeric_text:
                self.coerce_numeric()
            self.drop_by_rules()
            self.datetimes()
            self.drop_text()
            if len(self.audit) == before:
                break
        if self.df.shape[1] < 2:
            raise CleaningError("No feature columns are left after cleaning.")

    def column_types(self) -> dict[str, str]:
        types: dict[str, str] = {}
        for c in self.df.columns:
            if c == self.target:
                continue
            t = self.forced.get(c) or infer_type(self.df[c])
            if t in ("id_like", "text", "constant", "datetime"):  # kept only by a user override
                t = "numeric" if pd.api.types.is_numeric_dtype(self.df[c]) else "categorical"
            types[c] = t
        return types


def clean(
    df: pd.DataFrame,
    target: str,
    options: CleaningOptions | None = None,
    overrides: dict[str, ColumnOverride] | None = None,
) -> CleanResult:
    """Never modifies `df`. Raises CleaningError if nothing trainable is left."""
    if target not in df.columns:
        raise CleaningError(f"Target column '{target}' not found.")
    overrides = overrides or {}
    if target in overrides:
        raise CleaningError("The target cannot have a column override (V-11).")
    c = _Cleaner(df, target, options or CleaningOptions(), overrides)
    c.run()
    return CleanResult(c.df.reset_index(drop=True), c.audit, c.column_types(), df.shape, c.df.shape)


def save_cleaned(result: CleanResult, folder: Path) -> dict[str, Path]:
    """`cleaned.parquet`, `cleaned.csv` (formula-escaped) and `audit.json`."""
    folder.mkdir(parents=True, exist_ok=True)
    paths = {k: folder / k for k in ("cleaned.parquet", "cleaned.csv", "audit.json")}
    result.df.to_parquet(paths["cleaned.parquet"], engine="pyarrow", index=False)
    write_csv_safe(result.df, paths["cleaned.csv"])
    paths["audit.json"].write_text(
        json.dumps([asdict(a) for a in result.audit], indent=2, default=str), encoding="utf-8"
    )
    return paths
