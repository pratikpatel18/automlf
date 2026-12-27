from functools import partial
from math import ceil
from typing import Any

import numpy as np
from sklearn.ensemble import ExtraTreesClassifier, ExtraTreesRegressor
from sklearn.feature_selection import (
    SelectFromModel,
    SelectPercentile,
    VarianceThreshold,
    mutual_info_classif,
    mutual_info_regression,
)

from automl_forge.core.processing.registry import ALL_TASKS, ProcessingOption, register


class KeepPercent:
    """Picklable `max_features` callable for SelectFromModel."""

    def __init__(self, percent: int):
        self.percent = percent

    def __call__(self, X: Any) -> int:
        return max(1, ceil(np.asarray(X).shape[1] * self.percent / 100))


def _mutual_info(params: dict[str, Any], seed: int) -> SelectPercentile:
    fn = mutual_info_regression if params["task"] == "regression" else mutual_info_classif
    return SelectPercentile(partial(fn, random_state=seed), percentile=params["keep_percent"])


def _model_based(params: dict[str, Any], seed: int) -> SelectFromModel:
    cls = ExtraTreesRegressor if params["task"] == "regression" else ExtraTreesClassifier
    forest = cls(n_estimators=100, random_state=seed, n_jobs=1)
    return SelectFromModel(
        forest, threshold=-np.inf, max_features=KeepPercent(params["keep_percent"])
    )


for value, label, about, build in [
    ("none", "None", "Use every column", lambda p, s: None),
    ("variance", "Variance threshold", "Drop columns that hardly change",
     lambda p, s: VarianceThreshold(0.01)),
    ("mutual_info", "Mutual information", "Keep the columns that say most about the target",
     _mutual_info),
    ("model_based", "Model-based (ExtraTrees)", "Keep the columns a quick forest relies on",
     _model_based),
]:  # fmt: skip
    register(ProcessingOption("feature_selection", value, label, about, ("all",), ALL_TASKS, build))
