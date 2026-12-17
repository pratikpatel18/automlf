from typing import Any

from sklearn.naive_bayes import GaussianNB

from automl_forge.core.registry.base import AlgorithmPlugin, ExplainerKind, TaskType, register


@register
class NaiveBayesPlugin(AlgorithmPlugin):
    key = "naive_bayes"
    display_name = "Gaussian Naive Bayes"
    description = "Very fast probabilistic baseline"
    task_types = {TaskType.BINARY, TaskType.MULTICLASS}
    speed = "very fast"
    interpretability = "medium"
    needs_scaling = False
    supports_class_weight = False
    max_train_rows = None
    explainer = ExplainerKind.KERNEL

    def build(self, task: TaskType, params: dict[str, Any], seed: int) -> GaussianNB:
        return GaussianNB(**params)

    def default_params(self, task: TaskType) -> dict[str, Any]:
        return {"var_smoothing": 1e-9}

    def search_space(self, trial: Any, task: TaskType) -> dict[str, Any]:
        return {"var_smoothing": trial.suggest_float("var_smoothing", 1e-11, 1e-5, log=True)}
