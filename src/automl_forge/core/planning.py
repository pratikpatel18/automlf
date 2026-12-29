"""Plan resolver (ARCHITECTURE.md §9): precedence column override > explicit global > auto rule.

One implementation serves `POST /jobs/plan` (stats from the light profile) and the Preprocessor
(stats from the training split), so preview and real run agree. Validation rules V-06…V-11 live
here; V-01…V-05 and V-12…V-16 belong to the job-config layer (Phases 9-10).

`stats` is a plain dict (JSON friendly):
    {"n_train": int, "imbalance_ratio": float|None, "minority_count": int|None,
     "target_min": float|None,
     "columns": {name: {"type": "numeric|categorical|boolean", "missing_pct": float,
                        "skew": float, "outlier_pct": float, "n_levels": int}}}
"""

import math
from dataclasses import asdict, dataclass, field
from typing import Any, Literal, Protocol

from automl_forge.core.context import AuditEntry
from automl_forge.core.processing.registry import options
from automl_forge.core.schemas import ColumnOverride, PreprocessingOptions

By = Literal["user", "auto", "system"]
KNN_MAX_ROWS = 100_000
MAX_ONEHOT_HARD = 100
AUTO_OUTLIER_SHARE = 0.01
AUTO_SKEW = 1.0
AUTO_MISSING_INDICATOR = 0.05
AUTO_CAT_MISSING = 0.05
SMOTE_MIN_MINORITY = 6
NUMERIC_IMPUTE = {o.value for o in options("numeric_imputation")}
CATEGORICAL_IMPUTE = {o.value for o in options("categorical_imputation")}


class PluginLike(Protocol):
    """What the resolver needs from an algorithm plugin (Phase 9 provides the real ones)."""

    key: str
    needs_scaling: bool
    supports_class_weight: bool


@dataclass
class Decision:
    value: str
    by: By
    reason: str


@dataclass
class ColumnPlan:
    name: str
    type: str
    missing_pct: float
    imputation: Decision
    indicator: Decision | None = None  # numeric only
    skew: Decision | None = None  # numeric only
    encoding: Decision | None = None  # categorical only


@dataclass
class PipelinePlan:
    algorithm: str
    scaling: Decision
    outliers: dict[str, Decision]
    imbalance: Decision
    feature_selection: Decision
    pca: Decision
    target_transform: Decision


@dataclass
class ResolvedPlan:
    task_type: str
    columns: dict[str, ColumnPlan]
    pipelines: dict[str, PipelinePlan]
    warnings: list[dict[str, str]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class PlanValidationError(ValueError):
    def __init__(self, errors: list[dict[str, str]]):
        self.errors = errors
        super().__init__("; ".join(f"{e['rule']}: {e['message']}" for e in errors))


def _err(rule: str, message: str) -> dict[str, str]:
    return {"rule": rule, "message": message}


def _is_classification(task: str) -> bool:
    return task in ("binary", "multiclass")


def validate(
    stats: dict[str, Any],
    o: PreprocessingOptions,
    overrides: dict[str, ColumnOverride],
    task: str,
    cv_folds: int,
) -> list[dict[str, str]]:
    errors: list[dict[str, str]] = []
    cols = stats["columns"]
    # V-11: overrides must name real, non-target columns and fit the column's final type
    for name, ov in overrides.items():
        if ov.type == "exclude":
            continue
        if name not in cols:
            errors.append(
                _err(
                    "V-11",
                    f"Override for '{name}': not a feature column (missing, excluded or dropped).",
                )
            )
            continue
        kind = cols[name]["type"]
        allowed = {
            "numeric": NUMERIC_IMPUTE,
            "categorical": CATEGORICAL_IMPUTE,
            "boolean": {"most_frequent"},
        }
        if ov.imputation and ov.imputation not in allowed[kind]:
            errors.append(
                _err("V-11", f"Imputation '{ov.imputation}' does not fit {kind} column '{name}'.")
            )
        if ov.encoding and kind != "categorical":
            errors.append(_err("V-11", f"Encoding does not apply to {kind} column '{name}'."))
        if ov.outliers and kind != "numeric":
            errors.append(
                _err("V-11", f"Outlier handling does not apply to {kind} column '{name}'.")
            )
    # V-06 / V-07: task-specific options
    if task == "regression" and o.imbalance not in ("auto", "none"):
        errors.append(_err("V-06", "Imbalance handling must be 'auto' or 'none' for regression."))
    if task != "regression" and o.target_transform != "none":
        errors.append(_err("V-07", "A target transform is only available for regression."))
    if (
        task == "regression"
        and o.target_transform == "log1p"
        and (stats.get("target_min") is None or stats["target_min"] < 0)
    ):
        errors.append(_err("V-07", "log1p needs a target with no negative values."))
    # V-08: KNN imputation is quadratic
    knn = o.numeric_imputation == "knn" or any(ov.imputation == "knn" for ov in overrides.values())
    if knn and stats["n_train"] > KNN_MAX_ROWS:
        errors.append(_err("V-08", f"KNN imputation is limited to {KNN_MAX_ROWS:,} training rows."))
    # V-09: one-hot on very high-cardinality columns
    for name, c in cols.items():
        if c["type"] != "categorical":
            continue
        col_ov = overrides.get(name)
        chosen = (col_ov.encoding if col_ov and col_ov.encoding else None) or o.encoding
        if chosen == "onehot" and c["n_levels"] > MAX_ONEHOT_HARD:
            levels = f"{c['n_levels']} levels > {MAX_ONEHOT_HARD}"
            errors.append(_err("V-09", f"One-hot is rejected for '{name}' ({levels})."))
    # V-10: explicit SMOTE needs enough minority rows in a CV training fold
    if o.imbalance == "smote" and _is_classification(task):
        in_fold = _minority_in_fold(stats, cv_folds)
        if in_fold < SMOTE_MIN_MINORITY:
            need = f"at least {SMOTE_MIN_MINORITY} minority rows per training fold (has {in_fold})"
            errors.append(_err("V-10", f"SMOTE needs {need}."))
    return errors


def validate_selection(
    algorithms: list[str], metric: str, task_type: str, stats: dict[str, Any]
) -> list[dict[str, str]]:
    """V-04 (algorithms) and V-05 (metric). `stats` may carry `target_has_zero`."""
    from automl_forge.core import metrics as metric_registry
    from automl_forge.core import registry

    errors: list[dict[str, str]] = []
    if not algorithms:
        errors.append(_err("V-04", "Select at least one algorithm."))
    for dup in sorted({a for a in algorithms if algorithms.count(a) > 1}):
        errors.append(_err("V-04", f"Algorithm '{dup}' is selected more than once."))
    for key in dict.fromkeys(algorithms):
        try:
            plugin = registry.get(key)
        except KeyError:
            errors.append(_err("V-04", f"Unknown algorithm '{key}'."))
            continue
        if task_type not in {str(t) for t in plugin.task_types}:
            errors.append(_err("V-04", f"'{key}' does not support {task_type} tasks."))
    try:
        chosen = metric_registry.get(metric)
    except KeyError:
        errors.append(_err("V-05", f"Unknown metric '{metric}'."))
    else:
        if task_type not in chosen.task_types:
            errors.append(_err("V-05", f"Metric '{metric}' does not support {task_type} tasks."))
        elif metric == "mape" and stats.get("target_has_zero"):
            errors.append(_err("V-05", "MAPE is undefined when the target contains zeros."))
    return errors


def check_selection(
    algorithms: list[str], metric: str, task_type: str, stats: dict[str, Any]
) -> None:
    errors = validate_selection(algorithms, metric, task_type, stats)
    if errors:
        raise PlanValidationError(errors)


def _minority_in_fold(stats: dict[str, Any], cv_folds: int) -> int:
    return math.floor((stats.get("minority_count") or 0) * (cv_folds - 1) / cv_folds)


def _column_plan(
    name: str, st: dict[str, Any], ov: ColumnOverride | None, o: PreprocessingOptions
) -> ColumnPlan:
    kind, miss = st["type"], st["missing_pct"]
    skew = abs(st.get("skew") or 0.0)
    if kind == "numeric":
        if ov and ov.imputation:
            imp = Decision(ov.imputation, "user", f"Column override: {ov.imputation}")
        elif o.numeric_imputation != "auto":
            imp = Decision(o.numeric_imputation, "user", f"Global choice: {o.numeric_imputation}")
        elif skew > AUTO_SKEW:
            imp = Decision("median", "auto", f"|skew| {skew:.2f} > {AUTO_SKEW:g}")
        else:
            imp = Decision("mean", "auto", f"|skew| {skew:.2f} ≤ {AUTO_SKEW:g}")
        if o.missing_indicators == "auto":
            on = miss > AUTO_MISSING_INDICATOR
            ind = Decision(
                "on" if on else "off",
                "auto",
                f"{miss:.0%} missing {'>' if on else '≤'} {AUTO_MISSING_INDICATOR:.0%}",
            )
        else:
            ind = Decision(o.missing_indicators, "user", f"Global choice: {o.missing_indicators}")
        if o.skew_transform != "none" and skew > AUTO_SKEW:
            sk = Decision(o.skew_transform, "user", f"|skew| {skew:.2f} > {AUTO_SKEW:g}")
        else:
            sk = Decision(
                "none",
                "user" if o.skew_transform != "none" else "auto",
                "not skewed" if o.skew_transform != "none" else "skew transform off",
            )
        return ColumnPlan(name, kind, miss, imp, indicator=ind, skew=sk)
    if kind == "boolean":
        return ColumnPlan(name, kind, miss, Decision("most_frequent", "system", "Boolean column"))
    if ov and ov.imputation:
        imp = Decision(ov.imputation, "user", f"Column override: {ov.imputation}")
    elif o.categorical_imputation != "auto":
        imp = Decision(
            o.categorical_imputation, "user", f"Global choice: {o.categorical_imputation}"
        )
    elif miss <= AUTO_CAT_MISSING:
        imp = Decision("most_frequent", "auto", f"{miss:.0%} missing ≤ {AUTO_CAT_MISSING:.0%}")
    else:
        imp = Decision("constant_missing", "auto", f"{miss:.0%} missing > {AUTO_CAT_MISSING:.0%}")
    levels = st["n_levels"]
    if ov and ov.encoding:
        enc = Decision(ov.encoding, "user", f"Column override: {ov.encoding}")
    elif o.encoding != "auto":
        enc = Decision(o.encoding, "user", f"Global choice: {o.encoding}")
    elif levels <= o.max_onehot_levels:
        enc = Decision("onehot", "auto", f"{levels} levels ≤ {o.max_onehot_levels}")
    else:
        enc = Decision("target", "auto", f"{levels} levels > {o.max_onehot_levels}")
    return ColumnPlan(name, kind, miss, imp, encoding=enc)


def _scaling(plugin: PluginLike, o: PreprocessingOptions) -> Decision:
    if o.scaling != "auto":
        d = Decision(o.scaling, "user", f"Global choice: {o.scaling}")
    elif plugin.needs_scaling:
        d = Decision("standard", "auto", f"{plugin.key} is scale-sensitive")
    else:
        d = Decision("none", "auto", f"{plugin.key} does not need scaling")
    if o.pca.enabled and d.value != "standard":
        d = Decision("standard", "system", "PCA needs standardized inputs")
    return d


def _outliers(
    plugin: PluginLike,
    cols: dict[str, ColumnPlan],
    stats: dict[str, Any],
    o: PreprocessingOptions,
    overrides: dict[str, ColumnOverride],
) -> dict[str, Decision]:
    out: dict[str, Decision] = {}
    for name, c in cols.items():
        if c.type != "numeric":
            continue
        share = stats["columns"][name].get("outlier_pct") or 0.0
        ov = overrides.get(name)
        if ov and ov.outliers:
            out[name] = Decision(ov.outliers, "user", f"Column override: {ov.outliers}")
        elif o.outliers != "auto":
            out[name] = Decision(o.outliers, "user", f"Global choice: {o.outliers}")
        elif plugin.needs_scaling and share > AUTO_OUTLIER_SHARE:
            out[name] = Decision(
                "iqr_cap",
                "auto",
                f"{share:.1%} outliers > {AUTO_OUTLIER_SHARE:.0%}, and the model needs scaling",
            )
        else:
            why = (
                "tree-based model"
                if not plugin.needs_scaling
                else f"{share:.1%} outliers ≤ {AUTO_OUTLIER_SHARE:.0%}"
            )
            out[name] = Decision("none", "auto", why)
    return out


def _imbalance(
    plugin: PluginLike, stats: dict[str, Any], o: PreprocessingOptions, task: str, cv_folds: int
) -> Decision:
    if not _is_classification(task):
        return Decision("none", "system", "Regression")
    if o.imbalance == "class_weight":
        if plugin.supports_class_weight:
            return Decision("class_weight", "user", "Global choice: class_weight")
        return Decision("none", "system", f"{plugin.key} does not support class weights")
    if o.imbalance != "auto":
        return Decision(o.imbalance, "user", f"Global choice: {o.imbalance}")
    ratio = stats.get("imbalance_ratio")
    if ratio is None or ratio >= 0.2:
        shown = "unknown" if ratio is None else f"{ratio:.2f}"
        return Decision("none", "auto", f"Ratio {shown} ≥ 0.2 → no resampling")
    if plugin.supports_class_weight:
        return Decision(
            "class_weight",
            "auto",
            f"Ratio {ratio:.2f} < 0.2 and {plugin.key} supports class weights",
        )
    if _minority_in_fold(stats, cv_folds) < SMOTE_MIN_MINORITY:
        return Decision(
            "none", "system", f"Ratio {ratio:.2f} < 0.2, but too few minority rows for SMOTE (V-10)"
        )
    return Decision(
        "smote", "auto", f"Ratio {ratio:.2f} < 0.2 and {plugin.key} has no class weights"
    )


def _shared_decisions(o: PreprocessingOptions) -> dict[str, Decision]:
    """Choices that do not depend on the algorithm."""
    fs, pca, tt = o.feature_selection, o.pca, o.target_transform
    off = Decision("none", "auto", "off")
    return {
        "feature_selection": Decision(fs.method, "user", f"keep {fs.keep_percent}%")
        if fs.method != "none"
        else off,
        "pca": Decision("on", "user", f"variance {pca.variance}")
        if pca.enabled
        else Decision("off", "auto", "off"),
        "target_transform": Decision(tt, "user", "Global choice") if tt != "none" else off,
    }


def resolve_plan(
    stats: dict[str, Any],
    options: PreprocessingOptions,
    overrides: dict[str, ColumnOverride] | None,
    task_type: str,
    plugins: list[PluginLike],
    *,
    cv_folds: int = 5,
) -> ResolvedPlan:
    """Raises PlanValidationError (all failed rules at once) or returns the decisions."""
    overrides = overrides or {}
    errors = validate(stats, options, overrides, task_type, cv_folds)
    if errors:
        raise PlanValidationError(errors)
    cols = {n: _column_plan(n, st, overrides.get(n), options) for n, st in stats["columns"].items()}
    shared = _shared_decisions(options)
    pipelines = {
        p.key: PipelinePlan(
            algorithm=p.key,
            scaling=_scaling(p, options),
            outliers=_outliers(p, cols, stats, options, overrides),
            imbalance=_imbalance(p, stats, options, task_type, cv_folds),
            **shared,
        )
        for p in plugins
    }
    plan = ResolvedPlan(task_type, cols, pipelines)
    plan.warnings = _warnings(plan, stats, options, plugins)
    return plan


def _warnings(
    plan: ResolvedPlan, stats: dict[str, Any], o: PreprocessingOptions, plugins: list[PluginLike]
) -> list[dict[str, str]]:
    w: list[dict[str, str]] = []
    ordinal = any(c.encoding and c.encoding.value == "ordinal" for c in plan.columns.values())
    linear = [p.key for p in plugins if str(getattr(p, "explainer", "")).upper().endswith("LINEAR")]
    names = ", ".join(linear)
    if ordinal and linear:
        w.append(
            {
                "code": "W-01",
                "message": f"Ordinal encoding implies a false order for linear models ({names}).",
            }
        )
    if o.pca.enabled:
        w.append(
            {
                "code": "W-02",
                "message": "PCA is on: explanations refer to components, not original columns.",
            }
        )
    ratio = stats.get("imbalance_ratio")
    if (
        ratio is not None
        and ratio < 0.05
        and o.imbalance == "none"
        and _is_classification(plan.task_type)
    ):
        w.append(
            {
                "code": "W-06",
                "message": f"Severe imbalance (ratio {ratio:.3f}) and imbalance handling is off.",
            }
        )
    return w


def plan_audit(plan: ResolvedPlan) -> list[AuditEntry]:
    """`preprocess` audit entries for the decisions worth showing (WALKTHROUGH.md cleaning log)."""

    def entry(action: str, column: str | None, d: Decision, **params: Any) -> AuditEntry:
        return AuditEntry("preprocess", action, column, d.by, d.reason, params)

    out: list[AuditEntry] = []
    for c in plan.columns.values():
        if c.type == "categorical":
            if c.encoding:
                out.append(entry(f"encode_{c.encoding.value}", c.name, c.encoding))
        if c.missing_pct > 0 or c.imputation.by == "user":
            out.append(entry("impute", c.name, c.imputation, strategy=c.imputation.value))
        if c.indicator and c.indicator.value == "on" and c.missing_pct > 0:
            out.append(entry("missing_indicator", c.name, c.indicator))
        if c.skew and c.skew.value != "none":
            out.append(entry("skew_transform", c.name, c.skew))
    for p in plan.pipelines.values():
        params = {"algorithm": p.algorithm}
        out.append(entry("scale", None, p.scaling, strategy=p.scaling.value, **params))
        capped = {n: d for n, d in p.outliers.items() if d.value != "none"}
        for n, d in capped.items():
            out.append(entry("cap_outliers", n, d, strategy=d.value, **params))
        out.append(entry("imbalance", None, p.imbalance, strategy=p.imbalance.value, **params))
        for label, d in (
            ("feature_selection", p.feature_selection),
            ("pca", p.pca),
            ("target_transform", p.target_transform),
        ):
            if d.value not in ("none", "off"):
                out.append(entry(label, None, d, strategy=d.value, **params))
    return out
