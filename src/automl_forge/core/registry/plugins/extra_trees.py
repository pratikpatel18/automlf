from typing import Any

from sklearn.ensemble import ExtraTreesClassifier, ExtraTreesRegressor

from automl_forge.core.registry.base import AlgorithmPlugin, ExplainerKind, TaskType, register


@register
class ExtraTreesPlugin(AlgorithmPlugin):
    key = "extra_trees"
    display_name = "Extra Trees"
    description = "Like a random forest with random split points: faster, smoother"
    task_types = {TaskType.BINARY, TaskType.MULTICLASS, TaskType.REGRESSION}
    speed = "medium"
    interpretability = "medium"
    needs_scaling = False
    supports_class_weight = True
    max_train_rows = None
    explainer = ExplainerKind.TREE

    def build(self, task: TaskType, params: dict[str, Any], seed: int) -> Any:
        cls = ExtraTreesRegressor if task == TaskType.REGRESSION else ExtraTreesClassifier
        return cls(random_state=seed, n_jobs=1, **params)

    def default_params(self, task: TaskType) -> dict[str, Any]:
        mf: Any = 1.0 if task == TaskType.REGRESSION else "sqrt"
        return {"n_estimators": 300, "max_depth": None, "min_samples_leaf": 1, "max_features": mf}

    def search_space(self, trial: Any, task: TaskType) -> dict[str, Any]:
        return {
            "n_estimators": trial.suggest_int("n_estimators", 100, 500, step=50),
            "max_depth": trial.suggest_int("max_depth", 3, 30),
            "min_samples_leaf": trial.suggest_int("min_samples_leaf", 1, 10),
            "max_features": trial.suggest_categorical("max_features", ["sqrt", "log2", 0.5, 1.0]),
        }
