"""Pipeline factory: ResolvedPlan -> one unfitted pipeline per algorithm (MENU_CARD.md §6 order).

    ColumnTransformer(numeric | missing flags | categorical | boolean)
      -> feature selection -> PCA -> sampler (SMOTE | undersample) -> model
      [wrapped in TransformedTargetRegressor if a target transform is set]

Every stateful step is inside the pipeline, so it is fitted on training folds only (ADR-003).
Parameter names for tuning: `model__*` (or `regressor__model__*` with a target transform).
"""

from collections import defaultdict
from typing import Any

from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.base import BaseEstimator, clone
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline

from automl_forge.core.planning import ResolvedPlan
from automl_forge.core.processing import registry
from automl_forge.core.schemas import PreprocessingOptions
from automl_forge.core.transformers.boolean_map import BooleanMapper


def _opt(step: str, value: str, seed: int, **params: Any) -> Any:
    return registry.get(step, value).build(params, seed)


def _preprocessor(plan: ResolvedPlan, algorithm: str, seed: int) -> ColumnTransformer:
    pp = plan.pipelines[algorithm]
    numeric: dict[tuple[str, str, str], list[str]] = defaultdict(list)
    categorical: dict[tuple[str, str], list[str]] = defaultdict(list)
    flags: list[str] = []
    booleans: list[str] = []
    for name, c in plan.columns.items():
        if c.type == "numeric":
            skew = c.skew.value if c.skew else "none"
            numeric[(c.imputation.value, pp.outliers[name].value, skew)].append(name)
            if c.indicator and c.indicator.value == "on":
                flags.append(name)
        elif c.type == "categorical":
            categorical[(c.imputation.value, c.encoding.value if c.encoding else "onehot")].append(
                name
            )
        else:
            booleans.append(name)
    parts: list[tuple[str, Any, list[str]]] = []
    for i, ((imp, cap, skew), names) in enumerate(numeric.items()):
        steps = [("impute", _opt("numeric_imputation", imp, seed))]
        for label, step, value in (
            ("cap", "outliers", cap),
            ("skew", "skew_transform", skew),
            ("scale", "scaling", pp.scaling.value),
        ):
            obj = _opt(step, value, seed)
            if obj is not None:
                steps.append((label, obj))
        parts.append((f"num_{i}", Pipeline(steps), names))
    if flags:
        parts.append(("flags", _opt("missing_indicators", "on", seed), flags))
    for i, ((imp, enc), names) in enumerate(categorical.items()):
        steps = [
            ("impute", _opt("categorical_imputation", imp, seed)),
            ("encode", _opt("encoding", enc, seed)),
        ]
        parts.append((f"cat_{i}", Pipeline(steps), names))
    if booleans:
        steps = [
            ("map", BooleanMapper()),
            ("impute", SimpleImputer(strategy="most_frequent", keep_empty_features=True)),
        ]
        parts.append(("bool", Pipeline(steps), booleans))
    return ColumnTransformer(
        parts, remainder="drop", verbose_feature_names_out=False, sparse_threshold=0.0
    )


def build_pipeline(
    plan: ResolvedPlan,
    algorithm: str,
    estimator: BaseEstimator,
    options: PreprocessingOptions,
    *,
    seed: int = 42,
    minority_in_fold: int = 6,
) -> BaseEstimator:
    """A fresh, unfitted pipeline for one algorithm. `estimator` is cloned, never modified."""
    pp = plan.pipelines[algorithm]
    task = plan.task_type
    model = clone(estimator)
    if pp.imbalance.value == "class_weight":
        if "class_weight" not in model.get_params():
            raise ValueError(
                f"{algorithm} has no class_weight parameter but the plan asks for one."
            )
        model.set_params(class_weight="balanced")
    steps: list[tuple[str, Any]] = [("preprocess", _preprocessor(plan, algorithm, seed))]
    fs = options.feature_selection
    selector = _opt(
        "feature_selection",
        pp.feature_selection.value,
        seed,
        task=task,
        keep_percent=fs.keep_percent,
    )
    if selector is not None:
        steps.append(("select", selector))
    if pp.pca.value == "on":
        steps.append(
            ("pca", PCA(n_components=options.pca.variance, svd_solver="full", random_state=seed))
        )
    sampler = _opt("imbalance", pp.imbalance.value, seed, minority_in_fold=minority_in_fold)
    if sampler is not None:
        steps.append(("sampler", sampler))
    steps.append(("model", model))
    pipe: BaseEstimator = ImbPipeline(steps) if sampler is not None else Pipeline(steps)
    tt = _opt("target_transform", pp.target_transform.value, seed)
    if tt is not None:
        pipe = TransformedTargetRegressor(regressor=pipe, check_inverse=False, **tt)
    return pipe
