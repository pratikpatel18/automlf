from typing import Any

from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

from automl_forge.core.registry.base import AlgorithmPlugin, ExplainerKind, TaskType, register


@register
class DecisionTreePlugin(AlgorithmPlugin):
    key = "decision_tree"
    display_name = "Decision Tree"
    description = "A single tree: easy to read, easy to overfit"
    task_types = {TaskType.BINARY, TaskType.MULTICLASS, TaskType.REGRESSION}
    speed = "fast"
    interpretability = "high"
    needs_scaling = False
    supports_class_weight = True
    max_train_rows = None
    explainer = ExplainerKind.TREE

    def build(self, task: TaskType, params: dict[str, Any], seed: int) -> Any:
        cls = DecisionTreeRegressor if task == TaskType.REGRESSION else DecisionTreeClassifier
        return cls(random_state=seed, **params)

    def default_params(self, task: TaskType) -> dict[str, Any]:
        return {"max_depth": 8, "min_samples_leaf": 5}

    def search_space(self, trial: Any, task: TaskType) -> dict[str, Any]:
        return {
            "max_depth": trial.suggest_int("max_depth", 2, 20),
            "min_samples_leaf": trial.suggest_int("min_samples_leaf", 1, 30),
        }
