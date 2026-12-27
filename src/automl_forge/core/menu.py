"""Menu schema for the UI (`GET /options/menu`, MENU_CARD.md §15).

Fields are read from the JobConfig models, so a new option or a changed range shows up here
without a second list. Labels and help come from the processing-option registry where one exists.
"""

import types
import uuid
from typing import Any, Literal, Union, get_args, get_origin

from annotated_types import Ge, Gt, Le, Lt
from pydantic import BaseModel
from pydantic.fields import FieldInfo

from automl_forge.core import metrics, registry
from automl_forge.core.job_config import PRESETS, JobConfig, preset_algorithms
from automl_forge.core.processing import registry as options
from automl_forge.core.processing.registry import ProcessingOption

AUTO_HELP = {
    "numeric_imputation": "Median if skewed (|skew| > 1), otherwise mean",
    "categorical_imputation": "Most frequent level up to 5% missing, otherwise a level of its own",
    "missing_indicators": "Flags for columns with more than 5% gaps",
    "outliers": "IQR capping for columns with outliers, only for models that need scaling",
    "scaling": "Standard scaling only for models that need it",
    "encoding": "One-hot up to the level limit, otherwise target encoding",
    "imbalance": "Class weights or SMOTE when the smallest class is under 0.2 of the largest",
}
STEP = {"method": "feature_selection"}  # menu field -> processing-option step name
TEXT = {  # option path -> (label, what it does); a new option without one shows its key
    "task_type": ("Kind of prediction", "Auto-detect reads it from the target column."),
    "data.exclude_columns": ("Leave out these columns", "They go before anything else happens."),
    "data.sample_rows": ("Use only this many rows", "A random sample. Empty means every row."),
    "data.seed": ("Random seed", "The same number gives the same split and the same result."),
    "cleaning.drop_duplicates": ("Remove duplicate rows", "Only rows that match exactly."),
    "cleaning.normalize_missing_tokens": (
        "Turn placeholders into blanks",
        "For text that only means there is no value.",
    ),
    "cleaning.missing_tokens": ("Placeholders", "Capital letters do not matter."),
    "cleaning.coerce_numeric_text": (
        "Turn text into numbers",
        "When at least 95% of a column's values are numbers.",
    ),
    "cleaning.drop_constant": ("Drop columns with one value", "They cannot help a model."),
    "cleaning.drop_id_like": (
        "Drop ID columns",
        "Such as a number that is different on every row.",
    ),
    "cleaning.drop_high_missing": ("Drop mostly empty columns", "The limit is the next option."),
    "cleaning.high_missing_threshold": (
        "Mostly empty means over",
        "Share of blank values: 0.6 is 60%.",
    ),
    "cleaning.datetime_features": (
        "Split dates into parts",
        "Off means date columns are dropped.",
    ),
    "cleaning.datetime_parts": ("Date parts to use", ""),
    "cleaning.leakage_suspects": (
        "Columns that give the answer away",
        "They match the target too well to be known in advance.",
    ),
    "preprocessing.numeric_imputation": ("Fill missing numbers with", ""),
    "preprocessing.categorical_imputation": ("Fill missing categories with", ""),
    "preprocessing.missing_indicators": ("Mark where values were missing", ""),
    "preprocessing.outliers": ("Outliers", ""),
    "preprocessing.skew_transform": ("Skewed numbers", ""),
    "preprocessing.scaling": ("Scale numbers", ""),
    "preprocessing.encoding": ("Turn categories into numbers", ""),
    "preprocessing.max_onehot_levels": (
        "One-hot level limit",
        "Auto uses target encoding for a column with more levels than this.",
    ),
    "preprocessing.feature_selection.method": ("Keep only useful columns", ""),
    "preprocessing.feature_selection.keep_percent": (
        "Percent of columns to keep",
        "For mutual information and model-based.",
    ),
    "preprocessing.pca.enabled": (
        "Combine columns with PCA",
        "Explanations then describe the combined columns, not your own.",
    ),
    "preprocessing.pca.variance": ("PCA: variance to keep", "0.95 keeps 95% of the information."),
    "preprocessing.imbalance": ("Uneven classes", ""),
    "preprocessing.target_transform": ("Transform the target", ""),
    "tuning.mode": ("Model settings", ""),
    "tuning.budget_minutes": (
        "Time budget in minutes",
        "For the whole run, shared by the models. A run can go a little over.",
    ),
    "tuning.max_trials_per_algorithm": (
        "Most tries per model",
        "Tuning stops here or when the time is up.",
    ),
    "evaluation.metric": ("Rank models by", "Every other metric is measured and shown too."),
    "evaluation.cv_folds": (
        "Cross-validation folds",
        "More folds give a steadier score and take longer.",
    ),
    "evaluation.test_size": (
        "Share of rows kept for the final test",
        "No model learns from these rows. 0.2 is 20%.",
    ),
    "eda.bivariate": ("Compare each column with the target", "Charts and statistical tests."),
    "eda.max_columns": (
        "Most columns to chart",
        "The ones most related to the target come first.",
    ),
    "eda.plot_sample_rows": ("Rows drawn in scatter and box plots", "Statistics use every row."),
    "explainability.enabled": ("Explain the predictions", "SHAP values: what pushed a score up."),
    "explainability.scope": ("Explain", ""),
    "explainability.local_samples": (
        "Single predictions to explain",
        "Rows from the test set, one chart each.",
    ),
    "output.report_formats": ("Report formats", ""),
    "output.include_cleaned_data": (
        "Put the cleaned data in the ZIP",
        "Turn this off for sensitive data.",
    ),
    "output.include_eda_report": ("Put the data report in the ZIP", ""),
    "output.models": ("Models in the ZIP", ""),
}
CHOICE_LABELS = {  # (menu field, value) -> label, where the value alone does not say it
    ("leakage_suspects", "drop"): "Drop them",
    ("leakage_suspects", "warn"): "Keep them and warn me",
    ("mode", "optuna"): "Tune each model (Optuna)",
    ("mode", "defaults_only"): "Standard settings, no tuning",
    ("scope", "best"): "The best model",
    ("scope", "top3"): "The best three models",
    ("models", "best"): "The best model",
    ("models", "all"): "Every model",
    ("datetime_parts", "dayofweek"): "day of week",
    ("datetime_parts", "is_weekend"): "weekend",
    ("report_formats", "pdf"): "PDF",
    ("report_formats", "html"): "HTML",
}
CLASSIFICATION_ONLY = {"imbalance"}
SECTIONS = [
    ("dataset", "Dataset & target", ["task_type", "data"]),
    ("cleaning", "Cleaning", ["cleaning"]),
    ("preprocessing", "Preprocessing", ["preprocessing"]),
    ("algorithms", "Algorithms", []),
    ("tuning", "Tuning", ["tuning"]),
    ("evaluation", "Evaluation", ["evaluation"]),
    ("eda", "EDA", ["eda"]),
    ("explainability", "Explainability", ["explainability"]),
    ("output", "Output", ["output"]),
]


def _unwrap(tp: Any) -> Any:
    if get_origin(tp) in (Union, types.UnionType):
        rest = [a for a in get_args(tp) if a is not type(None)]
        return rest[0] if len(rest) == 1 else tp
    return tp


def _bounds(info: FieldInfo) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for m in info.metadata:
        for cls, key in ((Ge, "min"), (Gt, "min"), (Le, "max"), (Lt, "max")):
            if isinstance(m, cls):
                out[key] = getattr(m, cls.__name__.lower())
    return out


def _choice(value: Any, field: str, task: str | None, facts: dict[str, Any]) -> dict[str, Any]:
    opt: ProcessingOption | None = None
    try:
        opt = options.get(STEP.get(field, field), str(value))
    except KeyError:
        pass
    c: dict[str, Any] = {
        "value": value,
        "label": CHOICE_LABELS.get((field, value))
        or (opt.label if opt else str(value).replace("_", " ").capitalize()),
    }
    if value == "auto":
        c["label"] = "Auto (recommended)"
    if value == "auto" and field in AUTO_HELP:
        c["help"] = AUTO_HELP[field]
    elif opt and opt.help:
        c["help"] = opt.help
    reason = _disabled_reason(field, value, opt, task, facts)
    c["disabled"] = reason is not None
    if reason:
        c["disabled_reason"] = reason
    return c


def _disabled_reason(
    field: str, value: Any, opt: ProcessingOption | None, task: str | None, facts: dict[str, Any]
) -> str | None:
    if task and value not in ("auto", "none"):
        if opt and task not in opt.task_types:
            return "Only for classification" if task == "regression" else "Only for regression"
        if field == "target_transform" and task != "regression":
            return "Only for regression"
        if field in CLASSIFICATION_ONLY and task == "regression":
            return "Only for classification"
    if field == "numeric_imputation" and value == "knn" and facts["n_rows"] > 100_000:
        return "Only up to 100,000 training rows"
    if field == "encoding" and value == "onehot" and facts["max_levels"] > 100:
        return "A column has more than 100 levels"
    return None


def _field(
    path: str, info: FieldInfo, default: Any, task: str | None, facts: dict[str, Any]
) -> dict[str, Any]:
    key = path.split(".")[-1]
    tp = _unwrap(info.annotation)
    label, about = TEXT.get(path, (key.replace("_", " ").capitalize(), ""))
    out: dict[str, Any] = {"key": path, "label": label, "default": default}
    if about:
        out["help"] = about
    if get_origin(tp) is Literal:
        out["type"] = "select"
        values = list(get_args(tp)) + ([None] if info.annotation != tp else [])
        out["choices"] = [
            {"value": None, "label": "Auto-detect"} if v is None else _choice(v, key, task, facts)
            for v in values
        ]
    elif get_origin(tp) is list and get_origin(get_args(tp)[0]) is Literal:
        out["type"] = "multiselect"
        out["choices"] = [
            {"value": v, "label": CHOICE_LABELS.get((key, v), str(v))}
            for v in get_args(get_args(tp)[0])
        ]
    elif get_origin(tp) is list:
        out["type"] = "list"
    elif tp is bool:
        out["type"] = "bool"
    elif tp in (int, float):
        out["type"] = "number"
        out.update(_bounds(info))
    else:
        out["type"] = "text"
    return out


def _walk(
    model: type[BaseModel],
    prefix: str,
    defaults: dict[str, Any],
    task: str | None,
    facts: dict[str, Any],
) -> list[dict[str, Any]]:
    fields: list[dict[str, Any]] = []
    for name, info in model.model_fields.items():
        sub = _unwrap(info.annotation)
        path = f"{prefix}.{name}" if prefix else name
        if isinstance(sub, type) and issubclass(sub, BaseModel):
            fields += _walk(sub, path, defaults[name], task, facts)
        else:
            fields.append(_field(path, info, defaults.get(name), task, facts))
    return fields


def _facts(columns: list[dict[str, Any]], n_rows: int) -> dict[str, Any]:
    num = [c for c in columns if c.get("detected_type") == "numeric"]
    cat = [c for c in columns if c.get("detected_type") == "categorical"]
    return {
        "n_rows": n_rows,
        "max_levels": max((c["n_unique"] for c in cat), default=0),
        "skewed": sum(1 for c in num if abs(c.get("skew") or 0) > 1),
        "outlier_cols": sum(1 for c in num if (c.get("outlier_pct") or 0) > 1),
        "n_numeric": len(num),
    }


def recommendations(facts: dict[str, Any]) -> dict[str, dict[str, str]]:
    """Per field: a suggested value and why, from the dataset's light profile."""
    rec: dict[str, dict[str, str]] = {}
    if facts["n_numeric"] and facts["skewed"] / facts["n_numeric"] >= 0.25:
        rec["preprocessing.skew_transform"] = {
            "value": "yeo_johnson",
            "reason": f"{facts['skewed']} of {facts['n_numeric']} numeric columns are skewed",
        }
    if facts["outlier_cols"]:
        rec["preprocessing.outliers"] = {
            "value": "auto",
            "reason": f"{facts['outlier_cols']} numeric columns have more than 1% outliers",
        }
    if facts["max_levels"] > 100:
        rec["preprocessing.encoding"] = {
            "value": "auto",
            "reason": "Some columns have over 100 levels; one-hot is not allowed for them",
        }
    return rec


def column_summaries(summary: dict[str, Any]) -> list[dict[str, Any]]:
    out = []
    for c in summary.get("columns", []):
        st = c.get("stats") or {}
        col = {
            "name": c["name"],
            "detected_type": c["inferred_type"],
            "missing_pct": c.get("missing_pct", 0.0),
            "n_unique": c["n_unique"],
        }
        if "skew" in st:
            col["skew"] = st["skew"]
            col["outlier_pct"] = st.get("outlier_pct", 0.0)
        out.append(col)
    return out


def build_menu(
    summary: dict[str, Any],
    n_rows: int,
    task: str | None,
    saved_presets: list[dict[str, str]],
) -> dict[str, Any]:
    columns = column_summaries(summary)
    facts = _facts(columns, n_rows)
    rec = recommendations(facts)
    defaults = JobConfig(dataset_id=uuid.UUID(int=0), target="_").model_dump(mode="json")
    by_section: dict[str, list[dict[str, Any]]] = {}
    for key, _, tops in SECTIONS:
        fields: list[dict[str, Any]] = []
        for top in tops:
            info = JobConfig.model_fields[top]
            sub = _unwrap(info.annotation)
            if isinstance(sub, type) and issubclass(sub, BaseModel):
                fields += _walk(sub, top, defaults[top], task, facts)
            else:
                fields.append(_field(top, info, defaults[top], task, facts))
        for f in fields:
            if f["key"] in rec:
                f["recommended"] = rec[f["key"]]["value"]
                f["recommendation_reason"] = rec[f["key"]]["reason"]
            elif f["type"] == "select" and any(c["value"] == "auto" for c in f["choices"]):
                f["recommended"] = "auto"
        by_section[key] = fields
    by_section["algorithms"] = [_algorithms_field(task)]
    metric = next(f for f in by_section["evaluation"] if f["key"] == "evaluation.metric")
    metric["type"] = "select"
    metric["choices"] = (
        [{"value": m.key, "label": m.display_name} for m in metrics.metrics_for(task or "binary")]
        if task
        else [{"value": m.key, "label": m.display_name} for m in metrics.METRICS.values()]
    )
    metric["default"] = metrics.default_metric(task) if task else None
    return {
        "task_type_detected": task,
        "presets": [k for k in PRESETS],
        "preset_values": PRESETS,
        "preset_algorithms": {p: preset_algorithms(p, task) for p in PRESETS} if task else {},
        "saved_presets": saved_presets,
        "columns": columns,
        "sections": [
            {"key": k, "title": title, "fields": by_section[k]} for k, title, _ in SECTIONS
        ],
        "column_overrides": {
            "type": ["numeric", "categorical", "boolean", "datetime", "exclude"],
            "imputation": [
                "mean",
                "median",
                "most_frequent",
                "constant_zero",
                "knn",
                "constant_missing",
            ],
            "encoding": ["onehot", "ordinal", "target"],
            "outliers": ["none", "iqr_cap", "zscore_cap"],
        },
    }


def _algorithms_field(task: str | None) -> dict[str, Any]:
    plugins = registry.for_task(task) if task else registry.all_plugins()
    return {
        "key": "algorithms",
        "label": "Algorithms",
        "type": "multiselect",
        "default": preset_algorithms("balanced", task) if task else None,
        "recommended": preset_algorithms("balanced", task) if task else None,
        "choices": [
            {
                "value": p.key,
                "label": p.display_name,
                "help": p.description,
                "speed": p.speed,
                "interpretability": p.interpretability,
            }
            for p in plugins
        ],
    }
