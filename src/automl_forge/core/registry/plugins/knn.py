from typing import Any

from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor

from automl_forge.core.registry.base import AlgorithmPlugin, ExplainerKind, TaskType, register


@register
class KNNPlugin(AlgorithmPlugin):
    key = "knn"
    display_name = "K-Nearest Neighbours"
    description = "Predicts from the closest training rows; trains on a sample above 20,000 rows"
    task_types = {TaskType.BINARY, TaskType.MULTICLASS, TaskType.REGRESSION}
    speed = "medium"
    interpretability = "low"
    needs_scaling = True
    supports_class_weight = False
    max_train_rows = 20_000
    explainer = ExplainerKind.KERNEL

    def build(self, task: TaskType, params: dict[str, Any], seed: int) -> Any:
        cls = KNeighborsRegressor if task == TaskType.REGRESSION else KNeighborsClassifier
        return cls(n_jobs=1, **params)

    def default_params(self, task: TaskType) -> dict[str, Any]:
        return {"n_neighbors": 15, "weights": "uniform", "p": 2}

    def search_space(self, trial: Any, task: TaskType) -> dict[str, Any]:
        return {
            "n_neighbors": trial.suggest_int("n_neighbors", 3, 50),
            "weights": trial.suggest_categorical("weights", ["uniform", "distance"]),
            "p": trial.suggest_int("p", 1, 2),
        }
