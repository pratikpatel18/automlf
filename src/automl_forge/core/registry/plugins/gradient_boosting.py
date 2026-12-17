from typing import Any

from sklearn.ensemble import (
    GradientBoostingClassifier,
    GradientBoostingRegressor,
    HistGradientBoostingClassifier,
    HistGradientBoostingRegressor,
)

from automl_forge.core.registry.base import AlgorithmPlugin, ExplainerKind, TaskType, register

ALL_TASKS = {TaskType.BINARY, TaskType.MULTICLASS, TaskType.REGRESSION}


@register
class GradientBoostingPlugin(AlgorithmPlugin):
    key = "gradient_boosting"
    display_name = "Gradient Boosting"
    description = "Classic sequential boosting (scikit-learn); accurate but slow"
    task_types = ALL_TASKS
    speed = "slow"
    interpretability = "medium"
    needs_scaling = False
    supports_class_weight = False
    max_train_rows = None
    explainer = ExplainerKind.TREE

    def build(self, task: TaskType, params: dict[str, Any], seed: int) -> Any:
        cls = (
            GradientBoostingRegressor if task == TaskType.REGRESSION else GradientBoostingClassifier
        )
        return cls(random_state=seed, **params)

    def default_params(self, task: TaskType) -> dict[str, Any]:
        return {"n_estimators": 200, "learning_rate": 0.1, "max_depth": 3, "subsample": 1.0}

    def search_space(self, trial: Any, task: TaskType) -> dict[str, Any]:
        return {
            "n_estimators": trial.suggest_int("n_estimators", 50, 400, step=50),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
            "max_depth": trial.suggest_int("max_depth", 2, 6),
            "subsample": trial.suggest_float("subsample", 0.5, 1.0),
            "min_samples_leaf": trial.suggest_int("min_samples_leaf", 1, 20),
        }


@register
class HistGradientBoostingPlugin(AlgorithmPlugin):
    key = "hist_gradient_boosting"
    display_name = "Hist Gradient Boosting"
    description = "Fast histogram-based boosting; handles missing values natively"
    task_types = ALL_TASKS
    speed = "fast"
    interpretability = "medium"
    needs_scaling = False
    supports_class_weight = True
    max_train_rows = None
    explainer = ExplainerKind.TREE

    def build(self, task: TaskType, params: dict[str, Any], seed: int) -> Any:
        cls = (
            HistGradientBoostingRegressor
            if task == TaskType.REGRESSION
            else HistGradientBoostingClassifier
        )
        return cls(random_state=seed, early_stopping=False, **params)

    def default_params(self, task: TaskType) -> dict[str, Any]:
        return {"max_iter": 200, "learning_rate": 0.1, "max_leaf_nodes": 31, "min_samples_leaf": 20}

    def search_space(self, trial: Any, task: TaskType) -> dict[str, Any]:
        return {
            "max_iter": trial.suggest_int("max_iter", 100, 500, step=50),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
            "max_leaf_nodes": trial.suggest_int("max_leaf_nodes", 8, 64),
            "min_samples_leaf": trial.suggest_int("min_samples_leaf", 5, 50),
            "l2_regularization": trial.suggest_float("l2_regularization", 1e-6, 10.0, log=True),
        }
