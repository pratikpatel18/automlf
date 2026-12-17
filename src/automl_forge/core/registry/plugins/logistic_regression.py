from typing import Any

from sklearn.linear_model import LogisticRegression

from automl_forge.core.registry.base import AlgorithmPlugin, ExplainerKind, TaskType, register


@register
class LogisticRegressionPlugin(AlgorithmPlugin):
    key = "logistic_regression"
    display_name = "Logistic Regression"
    description = "Linear baseline, very interpretable"
    task_types = {TaskType.BINARY, TaskType.MULTICLASS}
    speed = "fast"
    interpretability = "high"
    needs_scaling = True
    supports_class_weight = True
    max_train_rows = None
    explainer = ExplainerKind.LINEAR

    def build(self, task: TaskType, params: dict[str, Any], seed: int) -> LogisticRegression:
        return LogisticRegression(random_state=seed, **params)

    def default_params(self, task: TaskType) -> dict[str, Any]:
        return {"C": 1.0, "max_iter": 1000}

    def search_space(self, trial: Any, task: TaskType) -> dict[str, Any]:
        return {"C": trial.suggest_float("C", 1e-3, 1e2, log=True)}
