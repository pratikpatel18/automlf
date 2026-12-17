from typing import Any

from sklearn.linear_model import ElasticNet, Ridge

from automl_forge.core.registry.base import AlgorithmPlugin, ExplainerKind, TaskType, register


@register
class RidgePlugin(AlgorithmPlugin):
    key = "ridge"
    display_name = "Ridge Regression"
    description = "Regularised linear regression, fast and interpretable"
    task_types = {TaskType.REGRESSION}
    speed = "fast"
    interpretability = "high"
    needs_scaling = True
    supports_class_weight = False
    max_train_rows = None
    explainer = ExplainerKind.LINEAR

    def build(self, task: TaskType, params: dict[str, Any], seed: int) -> Ridge:
        return Ridge(random_state=seed, **params)

    def default_params(self, task: TaskType) -> dict[str, Any]:
        return {"alpha": 1.0}

    def search_space(self, trial: Any, task: TaskType) -> dict[str, Any]:
        return {"alpha": trial.suggest_float("alpha", 1e-3, 1e3, log=True)}


@register
class ElasticNetPlugin(AlgorithmPlugin):
    key = "elastic_net"
    display_name = "Elastic Net"
    description = "Linear regression with L1+L2 penalty; covers Lasso (l1_ratio=1)"
    task_types = {TaskType.REGRESSION}
    speed = "fast"
    interpretability = "high"
    needs_scaling = True
    supports_class_weight = False
    max_train_rows = None
    explainer = ExplainerKind.LINEAR

    def build(self, task: TaskType, params: dict[str, Any], seed: int) -> ElasticNet:
        return ElasticNet(random_state=seed, **params)

    def default_params(self, task: TaskType) -> dict[str, Any]:
        return {"alpha": 0.1, "l1_ratio": 0.5, "max_iter": 5000}

    def search_space(self, trial: Any, task: TaskType) -> dict[str, Any]:
        return {
            "alpha": trial.suggest_float("alpha", 1e-4, 10.0, log=True),
            "l1_ratio": trial.suggest_float("l1_ratio", 0.05, 1.0),
        }
