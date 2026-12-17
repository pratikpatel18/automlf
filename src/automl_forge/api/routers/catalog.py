"""Reference data for the Menu Card: the algorithm and metric registries (read-only)."""

from fastapi import APIRouter, Depends, Query

from automl_forge.api.deps import current_user
from automl_forge.api.schemas.catalog import AlgorithmOut, MetricOut
from automl_forge.common.enums import TaskType
from automl_forge.core import metrics, registry
from automl_forge.db.models import User

router = APIRouter(tags=["catalog"])
_ORDER = {t: i for i, t in enumerate(TaskType)}


@router.get("/algorithms", response_model=list[AlgorithmOut])
def list_algorithms(
    task_type: TaskType | None = Query(None), _: User = Depends(current_user)
) -> list[AlgorithmOut]:
    plugins = registry.for_task(task_type) if task_type else registry.all_plugins()
    return [
        AlgorithmOut(
            key=p.key,
            display_name=p.display_name,
            task_types=[str(t) for t in sorted(p.task_types, key=_ORDER.__getitem__)],
            speed=p.speed,
            interpretability=p.interpretability,
            needs_scaling=p.needs_scaling,
            supports_class_weight=p.supports_class_weight,
            max_train_rows=p.max_train_rows,
            explainer=str(p.explainer),
            description=p.description,
            recommended=registry.is_recommended(p.key, task_type),
        )
        for p in plugins
    ]


@router.get("/metrics", response_model=list[MetricOut])
def list_metrics(
    task_type: TaskType | None = Query(None), _: User = Depends(current_user)
) -> list[MetricOut]:
    tasks = [task_type] if task_type else list(TaskType)
    seen: dict[str, MetricOut] = {}
    for task in tasks:
        for x in metrics.metrics_for(task):
            seen.setdefault(
                x.key,
                MetricOut(
                    key=x.key,
                    display_name=x.display_name,
                    task_types=list(x.task_types),
                    greater_is_better=x.greater_is_better,
                    needs_proba=x.needs_proba,
                    is_default_for=list(x.is_default_for),
                ),
            )
    return list(seen.values())
