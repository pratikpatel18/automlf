from typing import Any

from sklearn.svm import SVC, SVR

from automl_forge.core.registry.base import AlgorithmPlugin, ExplainerKind, TaskType, register


@register
class SVMPlugin(AlgorithmPlugin):
    key = "svm"
    display_name = "Support Vector Machine"
    description = "Strong on small and medium data; trains on a sample above 20,000 rows"
    task_types = {TaskType.BINARY, TaskType.MULTICLASS, TaskType.REGRESSION}
    speed = "slow"
    interpretability = "low"
    needs_scaling = True
    supports_class_weight = True
    max_train_rows = 20_000
    explainer = ExplainerKind.KERNEL

    def build(self, task: TaskType, params: dict[str, Any], seed: int) -> Any:
        if task == TaskType.REGRESSION:
            return SVR(**params)
        return SVC(random_state=seed, **params)  # scores come from decision_function

    def default_params(self, task: TaskType) -> dict[str, Any]:
        return {"C": 1.0, "kernel": "rbf", "gamma": "scale"}

    def search_space(self, trial: Any, task: TaskType) -> dict[str, Any]:
        return {
            "C": trial.suggest_float("C", 1e-2, 1e2, log=True),
            "gamma": trial.suggest_float("gamma", 1e-4, 1.0, log=True),
        }
