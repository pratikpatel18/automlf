from pydantic import BaseModel


class AlgorithmOut(BaseModel):
    key: str
    display_name: str
    task_types: list[str]
    speed: str
    interpretability: str
    needs_scaling: bool
    supports_class_weight: bool
    max_train_rows: int | None
    explainer: str
    description: str
    recommended: bool


class MetricOut(BaseModel):
    key: str
    display_name: str
    task_types: list[str]
    greater_is_better: bool
    needs_proba: bool
    is_default_for: list[str]
