"""Algorithm plugin registry: `from automl_forge.core.registry import get, for_task`."""

from automl_forge.core.registry.base import AlgorithmPlugin, ExplainerKind, TaskType, register
from automl_forge.core.registry.registry import (
    RECOMMENDED,
    all_plugins,
    discover,
    for_task,
    get,
    is_recommended,
)

__all__ = [
    "RECOMMENDED",
    "AlgorithmPlugin",
    "ExplainerKind",
    "TaskType",
    "all_plugins",
    "discover",
    "for_task",
    "get",
    "is_recommended",
    "register",
]
