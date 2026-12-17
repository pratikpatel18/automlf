from typing import Any

from sklearn.neural_network import MLPClassifier, MLPRegressor

from automl_forge.core.registry.base import AlgorithmPlugin, ExplainerKind, TaskType, register


@register
class MLPPlugin(AlgorithmPlugin):
    key = "mlp"
    display_name = "Neural Network (MLP)"
    description = "Small feed-forward neural network (scikit-learn)"
    task_types = {TaskType.BINARY, TaskType.MULTICLASS, TaskType.REGRESSION}
    speed = "slow"
    interpretability = "low"
    needs_scaling = True
    supports_class_weight = False
    max_train_rows = None
    explainer = ExplainerKind.KERNEL

    def build(self, task: TaskType, params: dict[str, Any], seed: int) -> Any:
        p = dict(params)
        layers = tuple(
            int(n) for n in str(p.pop("hidden_layers")).split("-")
        )  # "64-32" -> (64, 32)
        cls = MLPRegressor if task == TaskType.REGRESSION else MLPClassifier
        return cls(hidden_layer_sizes=layers, early_stopping=True, random_state=seed, **p)

    def default_params(self, task: TaskType) -> dict[str, Any]:
        return {
            "hidden_layers": "64-32",
            "alpha": 1e-4,
            "learning_rate_init": 1e-3,
            "max_iter": 300,
        }

    def search_space(self, trial: Any, task: TaskType) -> dict[str, Any]:
        return {
            "hidden_layers": trial.suggest_categorical(
                "hidden_layers", ["64", "128", "64-32", "128-64"]
            ),
            "alpha": trial.suggest_float("alpha", 1e-6, 1e-1, log=True),
            "learning_rate_init": trial.suggest_float("learning_rate_init", 1e-4, 1e-2, log=True),
        }
