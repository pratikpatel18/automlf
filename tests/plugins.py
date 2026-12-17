"""Stand-in algorithm plugins for tests until the Phase 9 registry exists."""

from dataclasses import dataclass

from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LogisticRegression, Ridge


@dataclass(frozen=True)
class Plugin:
    key: str
    needs_scaling: bool
    supports_class_weight: bool
    explainer: str = "TREE"


LINEAR = Plugin("logistic_regression", True, True, "LINEAR")
TREE = Plugin("random_forest", False, True, "TREE")
NO_WEIGHT = Plugin("xgboost", False, False, "TREE")
RIDGE = Plugin("ridge", True, False, "LINEAR")
ALL = [LINEAR, TREE, NO_WEIGHT]

ESTIMATORS = {
    "logistic_regression": lambda task: LogisticRegression(max_iter=500),
    "random_forest": lambda task: (
        RandomForestRegressor(20, random_state=0)
        if task == "regression"
        else RandomForestClassifier(20, random_state=0)
    ),
    "xgboost": lambda task: (
        RandomForestRegressor(10, random_state=0)
        if task == "regression"
        else RandomForestClassifier(10, random_state=0)
    ),
    "ridge": lambda task: Ridge(),
}


def estimator_for(plugin: Plugin, task: str):
    return ESTIMATORS[plugin.key](task)


def make_data(task: str = "binary", n: int = 300, seed: int = 0):
    """Mixed-type fixture: skewed/outlying/missing numerics, low- and high-cardinality text, booleans."""
    import numpy as np
    import pandas as pd

    from automl_forge.core.agents.preprocessor import training_stats  # noqa: F401  (import check)

    rng = np.random.default_rng(seed)
    num = rng.normal(size=n)
    X = pd.DataFrame(
        {
            "num": np.where(rng.random(n) < 0.1, np.nan, num),
            "skewed": np.exp(rng.normal(0, 1.5, n)),
            "outl": np.where(rng.random(n) < 0.03, 1e4, rng.normal(size=n)),
            "city": rng.choice(list("abcd"), n),
            "many": [f"k{i % 40}" for i in range(n)],
            "flag": rng.choice(["yes", "no"], n),
        }
    )
    X.loc[rng.random(n) < 0.05, "city"] = np.nan
    if task == "regression":
        y = pd.Series(1 + num * 2 + (X["city"] == "a") + rng.normal(0, 0.3, n), name="y")
        y = y - y.min() + 0.1
    elif task == "multiclass":
        y = pd.Series(np.where(num > 0.5, "hi", np.where(num < -0.5, "lo", "mid")), name="y")
    else:
        y = pd.Series(np.where(num + rng.normal(0, 0.5, n) > 0.4, "yes", "no"), name="y")
    types = {
        "num": "numeric",
        "skewed": "numeric",
        "outl": "numeric",
        "city": "categorical",
        "many": "categorical",
        "flag": "boolean",
    }
    return X, y, types
