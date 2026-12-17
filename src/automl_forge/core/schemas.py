"""Job-config sections used by the core agents (MENU_CARD.md). Validation rules V-11/V-13/V-14."""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

DATETIME_PARTS = ("year", "month", "day", "dayofweek", "is_weekend", "hour")
Part = Literal["year", "month", "day", "dayofweek", "is_weekend", "hour"]
DEFAULT_TOKENS = ["", "NA", "N/A", "null", "None", "?", "-"]


def _default_parts() -> list[Part]:
    return ["year", "month", "day", "dayofweek", "is_weekend"]


class CleaningOptions(BaseModel):
    """MENU_CARD.md §5. Cleaning is stateless: nothing here is learned from the data."""

    model_config = ConfigDict(extra="forbid")

    drop_duplicates: bool = True
    normalize_missing_tokens: bool = True
    missing_tokens: list[str] = Field(default_factory=lambda: list(DEFAULT_TOKENS), max_length=20)
    coerce_numeric_text: bool = True
    drop_constant: bool = True
    drop_id_like: bool = True
    drop_high_missing: bool = True
    high_missing_threshold: float = Field(default=0.60, ge=0.30, le=0.95)
    datetime_features: bool = True
    datetime_parts: list[Part] = Field(default_factory=_default_parts, min_length=1)
    leakage_suspects: Literal["drop", "warn"] = "drop"

    @field_validator("missing_tokens")
    @classmethod
    def _short_tokens(cls, v: list[str]) -> list[str]:
        if any(len(t) > 20 for t in v):
            raise ValueError("each missing token must be at most 20 characters (V-14)")
        return v


class ColumnOverride(BaseModel):
    """MENU_CARD.md §7. The Cleaner reads `type`; the Preprocessor reads the other fields."""

    model_config = ConfigDict(extra="forbid")

    type: Literal["numeric", "categorical", "boolean", "datetime", "exclude"] | None = None
    imputation: (
        Literal["mean", "median", "most_frequent", "constant_zero", "knn", "constant_missing"]
        | None
    ) = None
    encoding: Literal["onehot", "ordinal", "target"] | None = None
    outliers: Literal["none", "iqr_cap", "zscore_cap"] | None = None
