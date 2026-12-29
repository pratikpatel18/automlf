"""Explainer agent, stage `explain` (AGENTS.md §9).

SHAP on the transformed features the model actually sees (TREE / LINEAR / KERNEL explainer chosen
by the plugin). If SHAP raises or takes longer than the timeout, the model is explained with
permutation importance on the *original* columns instead, and a `system` audit entry says so.

SHAP values are for the positive class (binary), per class averaged for the global ranking
(multiclass), or plain (regression). Tree models on probabilities and boosters on log-odds are not
on the same scale, so compare importances within a model, not across models."""

from __future__ import annotations

import json
import threading
from dataclasses import dataclass, field
from functools import partial
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import structlog
from scipy import sparse
from sklearn.compose import TransformedTargetRegressor
from sklearn.inspection import permutation_importance
from sklearn.pipeline import Pipeline

from automl_forge.core import plots, registry
from automl_forge.core.agents.trainer import ModelResult
from automl_forge.core.context import AuditEntry
from automl_forge.core.registry.base import ExplainerKind
from automl_forge.core.schemas import ExplainabilityOptions

log = structlog.get_logger()
KERNEL_BACKGROUND, KERNEL_ROWS = 100, 200
MAX_ROWS = 300  # rows SHAP explains for tree/linear models: a 300-tree forest costs ~0.2 s per row
TOP_N = 20


@dataclass
class Explanation:
    algorithm: str
    method: str  # shap_tree | shap_linear | shap_kernel | permutation
    feature_space: str  # "transformed" (SHAP) or "original" (permutation fallback)
    top_features: list[dict[str, Any]]
    files: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


@dataclass
class ExplainResult:
    status: str  # succeeded | skipped
    reason: str | None = None
    explanations: list[Explanation] = field(default_factory=list)
    audit: list[AuditEntry] = field(default_factory=list)


def _inner(model: Any) -> Any:
    """The fitted Pipeline inside a TransformedTargetRegressor, else the model itself."""
    return model.regressor_ if isinstance(model, TransformedTargetRegressor) else model


def _transform(pipe: Any, X: pd.DataFrame) -> tuple[Any, list[str]]:
    # a resampler (SMOTE) acts in training only and has no `transform`
    head = Pipeline([s for s in pipe.steps[:-1] if not hasattr(s[1], "fit_resample")])
    Xt = head.transform(X)
    Xt = Xt.toarray() if sparse.issparse(Xt) else np.asarray(Xt, dtype=float)
    try:
        names = [str(n) for n in head.get_feature_names_out()]
    except Exception:  # a custom step without feature names
        names = []
    if len(names) != Xt.shape[1]:
        names = [f"x{i}" for i in range(Xt.shape[1])]
    return Xt, names


def _shap_values(
    kind: ExplainerKind, estimator: Any, Xt: Any, task: str, seed: int
) -> tuple[Any, str, Any]:
    """(values (n, f, k) with k = classes explained, method, rows explained)."""
    import shap  # imported here: it is slow to import and only this stage needs it

    rng = np.random.default_rng(seed)
    if kind == ExplainerKind.KERNEL:
        background = shap.kmeans(Xt, min(KERNEL_BACKGROUND, len(Xt)))
        rows = Xt[rng.permutation(len(Xt))[:KERNEL_ROWS]]
        fn = estimator.predict if task == "regression" else estimator.predict_proba
        values = shap.KernelExplainer(fn, background).shap_values(rows, silent=True)
        method = "shap_kernel"
    else:
        rows = Xt[rng.permutation(len(Xt))[:MAX_ROWS]]
        if kind == ExplainerKind.TREE:
            values, method = shap.TreeExplainer(estimator).shap_values(rows), "shap_tree"
        else:
            explainer = shap.LinearExplainer(estimator, Xt)
            values, method = explainer.shap_values(rows), "shap_linear"
    arr = np.stack(values, axis=-1) if isinstance(values, list) else np.asarray(values)
    if arr.ndim == 2:
        arr = arr[:, :, None]
    if task == "binary" and arr.shape[2] == 2:
        arr = arr[:, :, 1:]  # the positive class
    return arr, method, rows


def _run_with_timeout(fn: Any, seconds: float) -> Any:
    """Runs `fn` in a daemon thread. shortcut: a timed-out run cannot be killed, it is left to
    finish in the background; move SHAP to a subprocess if that ever costs real CPU."""
    box: dict[str, Any] = {}

    def target() -> None:
        try:
            box["value"] = fn()
        except Exception as exc:
            box["error"] = exc

    t = threading.Thread(target=target, daemon=True)
    t.start()
    t.join(seconds)
    if t.is_alive():
        raise TimeoutError(f"SHAP took longer than {seconds:g}s")
    if "error" in box:
        raise box["error"]
    return box["value"]


def _importance_plot(name: str, title: str, names: list[str], values: Any) -> plots.PlotSpec:
    return plots.PlotSpec(
        name, title, "bar", "", "", [{"name": title, "x": values.tolist(), "y": names}]
    )


def _shap_plots(
    vals: Any, rows: Any, names: list[str], top: list[int], local: int
) -> list[plots.PlotSpec]:
    out = [
        _importance_plot(
            "global_bar",
            "Mean |SHAP| (global importance)",
            [names[i] for i in top],
            np.abs(vals).mean(axis=(0, 2))[top],
        )
    ]
    rng = np.random.default_rng(0)
    xs, ys, cs = [], [], []
    for pos, i in enumerate(top[:10]):  # beeswarm: SHAP value per row, coloured by feature value
        col = rows[:, i]
        span = np.ptp(col)
        xs += vals[:, i, 0].tolist()
        ys += (pos + rng.uniform(-0.3, 0.3, len(col))).tolist()
        cs += ((col - col.min()) / span if span else np.zeros_like(col)).tolist()
    out.append(
        plots.PlotSpec(
            "beeswarm",
            "SHAP values (top 10; colour = feature value)",
            "scatter",
            "SHAP value",
            "feature rank (0 = most important)",
            [{"name": "rows", "x": xs, "y": ys, "color": cs}],
        )
    )
    for i in top[:3]:
        out.append(
            plots.PlotSpec(
                f"dependence_{i}",
                f"Dependence: {names[i]}",
                "scatter",
                names[i],
                "SHAP value",
                [
                    {
                        "name": "rows",
                        "x": rows[:, i].tolist(),
                        "y": vals[:, i, 0].tolist(),
                        "color": rows[:, i].tolist(),
                    }
                ],
            )
        )
    for r in range(min(local, len(vals))):
        v = vals[r, :, 0]
        idx = np.argsort(-np.abs(v))[:10]
        out.append(
            _importance_plot(
                f"local_{r}", f"Row {r}: top contributions", [names[i] for i in idx], v[idx]
            )
        )
    return out


def _explain_shap(
    plugin_kind: ExplainerKind,
    model: Any,
    X_test: pd.DataFrame,
    task: str,
    local: int,
    seed: int,
    folder: Path,
) -> Explanation:
    pipe = _inner(model)
    Xt, names = _transform(pipe, X_test)
    vals, method, rows = _shap_values(plugin_kind, pipe[-1], Xt, task, seed)
    importance = np.abs(vals).mean(axis=(0, 2))
    order = np.argsort(-importance)
    top = [int(i) for i in order[:TOP_N]]
    warns = []
    if "pca" in pipe.named_steps:
        warns.append("W-02: PCA is on, so these are components, not original columns.")
    folder.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        folder / "shap_values.npz", values=vals, rows=rows, feature_names=np.array(names)
    )
    files = [str(folder / "shap_values.npz")]
    files += map(
        str, plots.save_plots(_shap_plots(vals, rows, names, top, local), folder / "plots")
    )
    return Explanation(
        "",
        method,
        "transformed",
        [
            {"rank": r + 1, "feature": names[i], "mean_abs_shap": float(importance[i])}
            for r, i in enumerate(top)
        ],
        files,
        warns,
    )


def _explain_permutation(
    model: Any, X_test: pd.DataFrame, y_test: Any, seed: int, folder: Path
) -> Explanation:
    res = permutation_importance(model, X_test, y_test, n_repeats=5, random_state=seed, n_jobs=1)
    order = np.argsort(-res.importances_mean)[:TOP_N]
    names = [str(c) for c in X_test.columns]
    top = [
        {"rank": r + 1, "feature": names[i], "importance": float(res.importances_mean[i])}
        for r, i in enumerate(order)
    ]
    spec = _importance_plot(
        "global_bar",
        "Permutation importance",
        [names[i] for i in order[:10]],
        res.importances_mean[order[:10]],
    )
    return Explanation(
        "",
        "permutation",
        "original",
        top,
        [str(p) for p in plots.save_plots([spec], folder / "plots")],
    )


def explain(
    order: list[str],
    results: list[ModelResult],
    X_test: pd.DataFrame,
    y_test: Any,
    task: str,
    options: ExplainabilityOptions,
    out_dir: Path,
    *,
    seed: int = 42,
    timeout_seconds: float = 120,
) -> ExplainResult:
    """`order` = algorithm keys best-first (the leaderboard). `scope=best` explains the first,
    `top3` the first three succeeded ones. `y_test` is the original target (labels or numbers)."""
    if not options.enabled:
        return ExplainResult("skipped", "explainability is disabled")
    by_key = {r.algorithm: r for r in results if r.status == "succeeded" and r.model_path}
    chosen = [k for k in order if k in by_key][: 3 if options.scope == "top3" else 1]
    if not chosen:
        return ExplainResult("skipped", "no model succeeded")
    out = ExplainResult("succeeded")
    for key in chosen:
        r = by_key[key]
        folder = out_dir / key
        model = joblib.load(r.model_path)
        kind = registry.get(key).explainer
        if task == "regression":
            y = np.asarray(y_test, dtype=float)
        else:
            index = {c: i for i, c in enumerate(r.classes or [])}
            y = np.array([index[str(v)] for v in y_test])
        try:
            ex = _run_with_timeout(
                partial(
                    _explain_shap, kind, model, X_test, task, options.local_samples, seed, folder
                ),
                timeout_seconds,
            )
        except Exception as exc:
            log.warning("shap_failed", algorithm=key, error=str(exc))
            out.audit.append(
                AuditEntry(
                    "explain",
                    "permutation_fallback",
                    None,
                    "system",
                    f"{key}: SHAP failed ({type(exc).__name__}: {str(exc)[:200]}); "
                    "explained with permutation importance on the original columns instead.",
                    {"algorithm": key, "explainer": str(kind)},
                )
            )
            ex = _explain_permutation(model, X_test, y, seed, folder)
        ex.algorithm = key
        (folder).mkdir(parents=True, exist_ok=True)
        (folder / "top_features.json").write_text(
            json.dumps(
                {
                    "algorithm": key,
                    "method": ex.method,
                    "feature_space": ex.feature_space,
                    "warnings": ex.warnings,
                    "top_features": ex.top_features,
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        ex.files.append(str(folder / "top_features.json"))
        out.explanations.append(ex)
    return out
