"""Job-config sections used by the core agents (MENU_CARD.md). Validation rules V-11/V-13/V-14."""

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from automl_forge.core.processing.registry import options

DATETIME_PARTS = ("year", "month", "day", "dayofweek", "is_weekend", "hour")
Part = Literal["year", "month", "day", "dayofweek", "is_weekend", "hour"]
DEFAULT_TOKENS = ["", "NA", "N/A", "null", "?", "-"]


def _choices(*steps: str, auto: bool = True) -> Any:
    """A closed enum of what the processing registry offers, so a new option is one file."""
    values = [o.value for step in steps for o in options(step)]
    return Literal[(*(["auto"] if auto else []), *values)]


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
    imputation: _choices("numeric_imputation", "categorical_imputation", auto=False) | None = None  # type: ignore[valid-type]
    encoding: _choices("encoding", auto=False) | None = None  # type: ignore[valid-type]
    outliers: _choices("outliers", auto=False) | None = None  # type: ignore[valid-type]


class FeatureSelection(BaseModel):
    model_config = ConfigDict(extra="forbid")

    method: _choices("feature_selection", auto=False) = "none"  # type: ignore[valid-type]
    keep_percent: int = Field(default=80, ge=10, le=100)


class PCAOptions(BaseModel):
    model_config = ConfigDict(extra="forbid")

    enabled: bool = False
    variance: float = Field(default=0.95, ge=0.50, le=0.99)


class PreprocessingOptions(BaseModel):
    """MENU_CARD.md §6. Everything here is fitted inside the model pipeline."""

    model_config = ConfigDict(extra="forbid")

    numeric_imputation: _choices("numeric_imputation") = "auto"  # type: ignore[valid-type]
    categorical_imputation: _choices("categorical_imputation") = "auto"  # type: ignore[valid-type]
    missing_indicators: _choices("missing_indicators") = "auto"  # type: ignore[valid-type]
    outliers: _choices("outliers") = "auto"  # type: ignore[valid-type]
    skew_transform: _choices("skew_transform", auto=False) = "none"  # type: ignore[valid-type]
    scaling: _choices("scaling") = "auto"  # type: ignore[valid-type]
    encoding: _choices("encoding") = "auto"  # type: ignore[valid-type]
    max_onehot_levels: int = Field(default=15, ge=2, le=100)
    feature_selection: FeatureSelection = Field(default_factory=FeatureSelection)
    pca: PCAOptions = Field(default_factory=PCAOptions)
    imbalance: _choices("imbalance") = "auto"  # type: ignore[valid-type]
    target_transform: _choices("target_transform", auto=False) = "none"  # type: ignore[valid-type]


class DataOptions(BaseModel):
    """MENU_CARD.md §4 (V-12, V-13)."""

    model_config = ConfigDict(extra="forbid")

    exclude_columns: list[str] = Field(default_factory=list, max_length=500)
    sample_rows: int | None = Field(default=None, ge=1_000, le=1_000_000)
    seed: int = Field(default=42, ge=0, le=2**31)


class TuningOptions(BaseModel):
    model_config = ConfigDict(extra="forbid")

    mode: Literal["optuna", "defaults_only"] = "optuna"
    budget_minutes: int = Field(default=10, ge=1, le=60)
    max_trials_per_algorithm: int = Field(default=50, ge=5, le=500)


class EvaluationOptions(BaseModel):
    """`metric=None` means the task's default (ADR-014); V-05 checks an explicit one."""

    model_config = ConfigDict(extra="forbid")

    metric: str | None = Field(default=None, max_length=40)
    cv_folds: Literal[3, 5, 10] = 5
    test_size: float = Field(default=0.20, ge=0.10, le=0.40)


class EdaOptions(BaseModel):
    model_config = ConfigDict(extra="forbid")

    bivariate: bool = True
    max_columns: int = Field(default=30, ge=10, le=100)
    plot_sample_rows: int = Field(default=5_000, ge=1_000, le=50_000)


class ExplainabilityOptions(BaseModel):
    model_config = ConfigDict(extra="forbid")

    enabled: bool = True
    scope: Literal["best", "top3"] = "best"
    local_samples: int = Field(default=5, ge=0, le=20)


class OutputOptions(BaseModel):
    """`report_formats` must be a non-empty subset of pdf/html (V-15)."""

    model_config = ConfigDict(extra="forbid")

    report_formats: list[Literal["pdf", "html"]] = Field(
        default=["pdf", "html"], min_length=1, max_length=2
    )
    include_cleaned_data: bool = True
    include_eda_report: bool = True
    models: Literal["best", "all"] = "best"
