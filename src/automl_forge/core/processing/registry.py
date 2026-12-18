"""Processing-option registry (ARCHITECTURE.md §9): every choice of MENU_CARD.md §6 as data.

The plan resolver picks choices; `build` turns a choice into an unfitted sklearn/imblearn object.
The Menu Card (Phase 10) reads this registry, so the UI menu stays in sync.
"""

import importlib
import pkgutil
import threading
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

CLASSIFICATION = ("binary", "multiclass")
ALL_TASKS = ("binary", "multiclass", "regression")


@dataclass(frozen=True)
class ProcessingOption:
    step: str
    value: str
    label: str
    help: str
    applies_to: tuple[str, ...]  # numeric | categorical | boolean | all
    task_types: tuple[str, ...]
    build: Callable[[dict[str, Any], int], Any]  # (params, seed) -> unfitted object or None


_REGISTRY: dict[tuple[str, str], ProcessingOption] = {}
_loaded = False
_lock = threading.Lock()  # parallel trainers all call `get()` on a cold registry


def register(option: ProcessingOption) -> ProcessingOption:
    key = (option.step, option.value)
    if key in _REGISTRY:
        raise ValueError(f"Duplicate processing option {key}")
    _REGISTRY[key] = option
    return option


def _load() -> None:
    global _loaded
    if _loaded:
        return
    with _lock:
        if _loaded:
            return
        from automl_forge.core.processing import steps

        for mod in pkgutil.iter_modules(steps.__path__):
            importlib.import_module(f"{steps.__name__}.{mod.name}")
        _loaded = True  # only after everything is registered, or a second thread sees half of it


def get(step: str, value: str) -> ProcessingOption:
    _load()
    try:
        return _REGISTRY[(step, value)]
    except KeyError:
        raise KeyError(f"Unknown processing option {step}={value}") from None


def options(step: str | None = None) -> list[ProcessingOption]:
    _load()
    return [o for (s, _), o in _REGISTRY.items() if step is None or s == step]
