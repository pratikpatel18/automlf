"""Algorithm plugin contract (ARCHITECTURE.md §8).

A plugin is a small class that declares its properties and knows how to build an estimator, its
default parameters, and an Optuna search space. Plugins register themselves with `@register`
and are discovered automatically (`registry.discover`).

Class labels are integers 0..k-1 by the time they reach a plugin (the Trainer encodes them),
because XGBoost's sklearn API requires it.
"""

from abc import ABC, abstractmethod
from enum import StrEnum
from typing import Any, ClassVar, Literal

from sklearn.base import BaseEstimator

from automl_forge.common.enums import TaskType

__all__ = ["AlgorithmPlugin", "ExplainerKind", "TaskType", "register"]

Speed = Literal["very fast", "fast", "medium", "slow"]
Interpretability = Literal["high", "medium", "low"]
_SPEEDS = {"very fast", "fast", "medium", "slow"}
_LEVELS = {"high", "medium", "low"}


class ExplainerKind(StrEnum):
    TREE = "TREE"
    LINEAR = "LINEAR"
    KERNEL = "KERNEL"


class AlgorithmPlugin(ABC):
    key: ClassVar[str]
    display_name: ClassVar[str]
    description: ClassVar[str]
    task_types: ClassVar[frozenset[TaskType] | set[TaskType]]
    speed: ClassVar[Speed]
    interpretability: ClassVar[Interpretability]
    needs_scaling: ClassVar[bool]  # drives "auto" scaling and outlier capping
    supports_class_weight: ClassVar[bool]  # drives "auto" imbalance handling
    max_train_rows: ClassVar[int | None]  # larger training sets are sampled (svm, knn)
    explainer: ClassVar[ExplainerKind]

    @abstractmethod
    def build(self, task: TaskType, params: dict[str, Any], seed: int) -> BaseEstimator:
        """An unfitted estimator. `params` is the default params merged with a trial's choices."""

    @abstractmethod
    def default_params(self, task: TaskType) -> dict[str, Any]:
        """Trial 0 of every study. JSON-serialisable."""

    @abstractmethod
    def search_space(self, trial: Any, task: TaskType) -> dict[str, Any]:
        """Sample parameters with `trial.suggest_*`; the result is merged over `default_params`."""


_PLUGINS: dict[str, AlgorithmPlugin] = {}
_REQUIRED = (
    "key", "display_name", "description", "task_types", "speed", "interpretability",
    "needs_scaling", "supports_class_weight", "max_train_rows", "explainer",
)  # fmt: skip


def register(cls: type[AlgorithmPlugin]) -> type[AlgorithmPlugin]:
    """Class decorator: validates the declared properties and stores one instance."""
    missing = [a for a in _REQUIRED if not hasattr(cls, a)]
    if missing:
        raise TypeError(f"{cls.__name__} is missing {', '.join(missing)}")
    if not cls.task_types or not all(isinstance(t, TaskType) for t in cls.task_types):
        raise TypeError(f"{cls.__name__}.task_types must be a non-empty set of TaskType")
    if cls.speed not in _SPEEDS or cls.interpretability not in _LEVELS:
        raise TypeError(f"{cls.__name__} has an invalid speed or interpretability")
    if cls.key in _PLUGINS:
        raise ValueError(f"Duplicate algorithm key '{cls.key}'")
    _PLUGINS[cls.key] = cls()
    return cls
