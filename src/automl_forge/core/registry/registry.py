"""Plugin discovery and lookup."""

import importlib
import pkgutil

from automl_forge.core.registry import base, plugins
from automl_forge.core.registry.base import AlgorithmPlugin, TaskType

# The `balanced` preset (MENU_CARD.md §3): what "Select recommended" ticks.
RECOMMENDED = {
    "classification": ("logistic_regression", "random_forest", "xgboost", "lightgbm"),
    "regression": ("ridge", "random_forest", "xgboost", "lightgbm"),
}
_discovered = False


def discover(package: str | None = None) -> None:
    """Import every module of the plugin package so its `@register` decorators run."""
    global _discovered
    if package is None and _discovered:
        return
    pkg = importlib.import_module(package) if package else plugins
    for mod in pkgutil.iter_modules(pkg.__path__):
        importlib.import_module(f"{pkg.__name__}.{mod.name}")
    if package is None:
        _discovered = True


def all_plugins() -> list[AlgorithmPlugin]:
    discover()
    return list(base._PLUGINS.values())


def get(key: str) -> AlgorithmPlugin:
    discover()
    try:
        return base._PLUGINS[key]
    except KeyError:
        raise KeyError(f"Unknown algorithm '{key}'") from None


def for_task(task: TaskType | str) -> list[AlgorithmPlugin]:
    task = TaskType(task)
    return [p for p in all_plugins() if task in p.task_types]


def is_recommended(key: str, task: TaskType | str | None = None) -> bool:
    if task is None:
        return any(key in keys for keys in RECOMMENDED.values())
    group = "regression" if TaskType(task) == TaskType.REGRESSION else "classification"
    return key in RECOMMENDED[group]
