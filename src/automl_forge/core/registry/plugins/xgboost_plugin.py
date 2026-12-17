from typing import Any

from automl_forge.core.registry.base import AlgorithmPlugin, ExplainerKind, TaskType, register


@register
class XGBoostPlugin(AlgorithmPlugin):
    key = "xgboost"
    display_name = "XGBoost"
    description = "Gradient boosting, a strong all-rounder for tabular data"
    task_types = {TaskType.BINARY, TaskType.MULTICLASS, TaskType.REGRESSION}
    speed = "medium"
    interpretability = "medium"
    needs_scaling = False
    supports_class_weight = (
        False  # no class_weight parameter for multiclass; imbalance=auto uses SMOTE
    )
    max_train_rows = None
    explainer = ExplainerKind.TREE

    def build(self, task: TaskType, params: dict[str, Any], seed: int) -> Any:
        from xgboost import XGBClassifier, XGBRegressor

        cls = XGBRegressor if task == TaskType.REGRESSION else XGBClassifier
        return cls(random_state=seed, n_jobs=1, tree_method="hist", verbosity=0, **params)

    def default_params(self, task: TaskType) -> dict[str, Any]:
        return {
            "n_estimators": 300,
            "max_depth": 6,
            "learning_rate": 0.1,
            "subsample": 0.8,
            "colsample_bytree": 0.8,
        }

    def search_space(self, trial: Any, task: TaskType) -> dict[str, Any]:
        return {
            "n_estimators": trial.suggest_int("n_estimators", 100, 600, step=50),
            "max_depth": trial.suggest_int("max_depth", 3, 10),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
            "subsample": trial.suggest_float("subsample", 0.5, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
            "min_child_weight": trial.suggest_int("min_child_weight", 1, 10),
            "reg_lambda": trial.suggest_float("reg_lambda", 1e-3, 10.0, log=True),
        }
