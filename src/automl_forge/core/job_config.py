"""The full Menu Card (MENU_CARD.md §14): `JobConfig`, presets and default filling."""

import uuid
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from automl_forge.core import metrics, registry
from automl_forge.core.schemas import (
    CleaningOptions,
    ColumnOverride,
    DataOptions,
    EdaOptions,
    EvaluationOptions,
    ExplainabilityOptions,
    OutputOptions,
    PreprocessingOptions,
    TuningOptions,
)

Preset = Literal["quick", "balanced", "thorough", "custom"]
# What each preset changes relative to the schema defaults (= `balanced`). MENU_CARD.md §3.
PRESETS: dict[str, dict[str, Any]] = {
    "quick": {
        "tuning": {"mode": "defaults_only", "budget_minutes": 2},
        "evaluation": {"cv_folds": 3},
        "explainability": {"local_samples": 3},
    },
    "balanced": {},
    "thorough": {
        "tuning": {"budget_minutes": 30},
        "explainability": {"scope": "top3", "local_samples": 10},
    },
}
QUICK_ALGORITHMS = {"classification": ("logistic_regression", "random_forest", "lightgbm")}
QUICK_ALGORITHMS["regression"] = ("ridge", "random_forest", "lightgbm")


def _merge(base: dict[str, Any], over: dict[str, Any]) -> dict[str, Any]:
    out = dict(base)
    for k, v in over.items():
        out[k] = _merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


class JobConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    dataset_id: uuid.UUID
    name: str | None = Field(default=None, max_length=200)
    preset: Preset = "balanced"
    target: str = Field(min_length=1, max_length=255)
    task_type: Literal["binary", "multiclass", "regression"] | None = None
    data: DataOptions = Field(default_factory=DataOptions)
    cleaning: CleaningOptions = Field(default_factory=CleaningOptions)
    preprocessing: PreprocessingOptions = Field(default_factory=PreprocessingOptions)
    column_overrides: dict[str, ColumnOverride] = Field(default_factory=dict, max_length=500)
    algorithms: list[str] | None = Field(default=None, max_length=20)  # None = the preset's set
    tuning: TuningOptions = Field(default_factory=TuningOptions)
    evaluation: EvaluationOptions = Field(default_factory=EvaluationOptions)
    eda: EdaOptions = Field(default_factory=EdaOptions)
    explainability: ExplainabilityOptions = Field(default_factory=ExplainabilityOptions)
    output: OutputOptions = Field(default_factory=OutputOptions)

    @model_validator(mode="before")
    @classmethod
    def _fill_from_preset(cls, raw: Any) -> Any:
        """Fields the request leaves out take the preset's values; fields it sets win."""
        if not isinstance(raw, dict):
            return raw
        return _merge(PRESETS.get(str(raw.get("preset", "balanced")), {}), raw)

    @field_validator("algorithms")
    @classmethod
    def _no_blank(cls, v: list[str] | None) -> list[str] | None:
        if v is not None and any(not a for a in v):
            raise ValueError("algorithm keys cannot be empty")
        return v


def preset_algorithms(preset: str, task: str) -> list[str]:
    if preset == "thorough":
        return [p.key for p in registry.for_task(task)]
    group = "regression" if task == "regression" else "classification"
    keys = QUICK_ALGORITHMS[group] if preset == "quick" else registry.RECOMMENDED[group]
    return list(keys)


def resolve_defaults(cfg: JobConfig, task: str) -> JobConfig:
    """Fill what depends on the task type: the preset's algorithms and the default metric."""
    update: dict[str, Any] = {}
    if cfg.algorithms is None:
        update["algorithms"] = preset_algorithms(cfg.preset, task)
    if cfg.evaluation.metric is None:
        update["evaluation"] = cfg.evaluation.model_copy(
            update={"metric": metrics.default_metric(task)}
        )
    return cfg.model_copy(update=update)
