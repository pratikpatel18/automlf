"""Evaluator agent, stage `compare` (AGENTS.md §8).

Ranks the trained models by cross-validated score (the test split is never used to choose, so the
test column stays an honest estimate), adds a dummy baseline, raises overfit / weak-signal
warnings, and writes the leaderboard and plots. Registering the champion is the caller's job
(`tracking.mlflow_client.Tracker.register_champion`)."""

from __future__ import annotations

import csv
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import structlog
from sklearn.dummy import DummyClassifier, DummyRegressor

from automl_forge.core import metrics, plots
from automl_forge.core.agents.trainer import ModelResult, encode_labels

log = structlog.get_logger()
OVERFIT_GAP = 0.10  # |CV - test| above this: overfit or unstable
WEAK_MARGIN = 0.02  # the best model must beat the baseline by more than this


def _diff(metric: str, a: float, b: float) -> float:
    """`a - b` on a comparable scale: absolute for higher-is-better metrics (AUC, F1, R2 are
    bounded), relative to `b` for lower-is-better ones (RMSE, log loss are unbounded)."""
    return a - b if metrics.get(metric).greater_is_better else (a - b) / max(abs(b), 1e-12)


@dataclass
class Evaluation:
    metric: str
    greater_is_better: bool
    baseline: dict[str, Any]
    items: list[dict[str, Any]] = field(default_factory=list)
    failed: list[dict[str, Any]] = field(default_factory=list)
    warnings: list[dict[str, Any]] = field(default_factory=list)

    @property
    def best(self) -> str | None:
        return self.items[0]["algorithm_key"] if self.items else None

    def to_dict(self) -> dict[str, Any]:
        return {**self.__dict__, "best": self.best}


def _baseline(task: str, metric: str, y_train: Any, y_test: Any) -> dict[str, Any]:
    if task == "regression":
        model: Any = DummyRegressor(strategy="mean")
        ytr, yte = np.asarray(y_train, dtype=float), np.asarray(y_test, dtype=float)
    else:
        ytr, yte, _ = encode_labels(pd.Series(y_train), pd.Series(y_test))
        model = DummyClassifier(strategy="prior")
    model.fit(np.zeros((len(ytr), 1)), ytr)
    X = np.zeros((len(yte), 1))
    scores, kind = metrics.get_scores(model, X)
    test = metrics.compute_all(task, yte, model.predict(X), scores, kind)
    return {"algorithm_key": "dummy", "test_score": test.get(metric), "test_metrics": test}


def _item(r: ModelResult, metric: str) -> dict[str, Any]:
    return {
        "algorithm_key": r.algorithm,
        "cv_mean": r.cv_mean,
        "cv_std": r.cv_std,
        "test_score": r.test_metrics.get(metric),
        "test_metrics": r.test_metrics,
        "fit_seconds": r.fit_seconds,
        "inference_ms_per_1k": r.latency_ms_per_1000,
        "model_size_bytes": r.size_bytes,
        "trials_done": r.n_trials,
        "best_params": r.params,
    }


def _order(item: dict[str, Any], metric: str) -> tuple[float, float, float]:
    """Best CV first (direction-aware; no CV score ranks last), then lower CV std, then faster."""
    inf = float("inf")
    return (
        -round(metrics.rank_value(metric, item["cv_mean"]), 9),
        item["cv_std"] if item["cv_std"] is not None else inf,
        item["inference_ms_per_1k"] if item["inference_ms_per_1k"] is not None else inf,
    )


def _warnings(
    items: list[dict[str, Any]], baseline: dict[str, Any], metric: str
) -> list[dict[str, Any]]:
    out = []
    for it in items:
        cv, test = it["cv_mean"], it["test_score"]
        if cv is not None and test is not None and abs(_diff(metric, cv, test)) > OVERFIT_GAP:
            out.append({"code": "overfit_gap", "algorithm": it["algorithm_key"],
                        "message": f"CV {cv:.3f} and test {test:.3f} differ by more than "
                                   f"{OVERFIT_GAP:.0%} (absolute for bounded metrics): "
                                   "overfit or unstable."})  # fmt: skip
    best, base = (items[0]["test_score"] if items else None), baseline["test_score"]
    if best is not None and base is not None:
        gain = _diff(metric, best, base) * (1 if metrics.get(metric).greater_is_better else -1)
        if gain <= WEAK_MARGIN:
            out.append({"code": "weak_signal", "algorithm": items[0]["algorithm_key"],
                        "message": f"Best test {metric} {best:.3f} does not beat the baseline "
                                   f"{base:.3f} by more than {WEAK_MARGIN:.0%} (absolute for "
                                   "bounded metrics): little signal in the features."})  # fmt: skip
    return out


def evaluate(
    results: list[ModelResult],
    y_train: Any,
    y_test: Any,
    task: str,
    metric: str,
) -> Evaluation:
    """Leaderboard for `results`. `y_train`/`y_test` are the original (un-encoded) targets."""
    baseline = _baseline(task, metric, y_train, y_test)
    ev = Evaluation(metric, metrics.get(metric).greater_is_better, baseline)
    ok = [r for r in results if r.status == "succeeded"]
    ev.failed = [{"algorithm_key": r.algorithm, "error": r.error} for r in results if r not in ok]
    ev.items = sorted((_item(r, metric) for r in ok), key=lambda i: _order(i, metric))
    for rank, it in enumerate(ev.items, 1):
        it["rank"] = rank
    ev.warnings = _warnings(ev.items, ev.baseline, metric)
    return ev


def save_leaderboard(ev: Evaluation, folder: Path) -> Path:
    """`leaderboard.csv` (ranked models, then the unranked baseline) and `leaderboard.json`."""
    folder.mkdir(parents=True, exist_ok=True)
    keys = sorted(
        {k for i in ev.items for k in i["test_metrics"]} | set(ev.baseline["test_metrics"])
    )
    head = ["rank", "algorithm", "cv_mean", "cv_std", "test_score", "fit_seconds",
            "inference_ms_per_1k", "model_size_bytes", "trials_done"]  # fmt: skip
    path = folder / "leaderboard.csv"
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(head + [f"test_{k}" for k in keys])
        for i in ev.items:
            w.writerow([i["rank"], i["algorithm_key"], *(i[c] for c in head[2:]),
                        *(i["test_metrics"].get(k) for k in keys)])  # fmt: skip
        b = ev.baseline
        w.writerow(["", "dummy", "", "", b["test_score"], "", "", "", "",
                    *(b["test_metrics"].get(k) for k in keys)])  # fmt: skip
    (folder / "leaderboard.json").write_text(json.dumps(ev.to_dict(), indent=2), encoding="utf-8")
    return path


def save_model_plots(
    results: list[ModelResult], X_test: pd.DataFrame, y_test: Any, task: str, folder: Path
) -> dict[str, list[Path]]:
    """`<folder>/<algorithm>/<plot>.png|json` for every succeeded model. A plot failure for one
    model is logged and skipped; it never fails the stage."""
    written: dict[str, list[Path]] = {}
    for r in results:
        if r.status != "succeeded" or not r.model_path:
            continue
        try:
            if task == "regression":
                y = np.asarray(y_test, dtype=float)
            else:
                index = {c: i for i, c in enumerate(r.classes or [])}
                y = np.array([index[str(v)] for v in y_test])
            specs = plots.make_plots(joblib.load(r.model_path), X_test, y, task, r.classes)
            written[r.algorithm] = plots.save_plots(specs, folder / r.algorithm)
        except Exception as exc:
            log.warning("plots_failed", algorithm=r.algorithm, error=str(exc))
    return written
