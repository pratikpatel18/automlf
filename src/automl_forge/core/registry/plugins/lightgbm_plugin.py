from typing import Any

from automl_forge.core.registry.base import AlgorithmPlugin, ExplainerKind, TaskType, register


@register
class LightGBMPlugin(AlgorithmPlugin):
    key = "lightgbm"
    display_name = "LightGBM"
    description = "Fast gradient boosting with leaf-wise trees"
    task_types = {TaskType.BINARY, TaskType.MULTICLASS, TaskType.REGRESSION}
    speed = "fast"
    interpretability = "medium"
    needs_scaling = False
    supports_class_weight = True
    max_train_rows = None
    explainer = ExplainerKind.TREE

    def build(self, task: TaskType, params: dict[str, Any], seed: int) -> Any:
        from lightgbm import LGBMClassifier, LGBMRegressor

        cls = LGBMRegressor if task == TaskType.REGRESSION else LGBMClassifier
        return cls(random_state=seed, n_jobs=1, verbose=-1, **params)

    def default_params(self, task: TaskType) -> dict[str, Any]:
        return {
            "n_estimators": 300, "learning_rate": 0.05, "num_leaves": 31,
            "subsample": 0.8, "subsample_freq": 1, "colsample_bytree": 0.8,
        }  # fmt: skip

    def search_space(self, trial: Any, task: TaskType) -> dict[str, Any]:
        return {
            "n_estimators": trial.suggest_int("n_estimators", 100, 600, step=50),
            "num_leaves": trial.suggest_int("num_leaves", 8, 128),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
            "subsample": trial.suggest_float("subsample", 0.5, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
            "min_child_samples": trial.suggest_int("min_child_samples", 5, 50),
            "reg_lambda": trial.suggest_float("reg_lambda", 1e-3, 10.0, log=True),
        }
