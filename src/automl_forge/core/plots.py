"""Evaluation plots (AGENTS.md §8). Each plot is built once as plain data, then rendered twice:
Plotly JSON for the UI and a matplotlib PNG for the report.

Classification: confusion matrix, ROC, precision-recall, calibration (one-vs-rest per class;
calibration needs probabilities, so it is skipped for decision-value models such as SVC).
Regression: predicted vs actual, residual histogram, residuals vs predicted."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")  # no display in workers
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import plotly.graph_objects as go  # noqa: E402
from sklearn import metrics as m  # noqa: E402
from sklearn.calibration import calibration_curve  # noqa: E402

from automl_forge.core import metrics  # noqa: E402


@dataclass
class PlotSpec:
    name: str
    title: str
    kind: str  # "line" | "scatter" | "hist" | "heatmap" | "bar" (horizontal, y = labels)
    xlabel: str = ""
    ylabel: str = ""
    series: list[dict[str, Any]] = field(
        default_factory=list
    )  # {"name", "x", "y", "dash"?, "color"?}
    labels: list[str] = field(default_factory=list)  # heatmap axes
    z: list[list[int]] = field(default_factory=list)


def _line(name: str, x: Any, y: Any, dash: bool = False) -> dict[str, Any]:
    return {"name": name, "x": np.asarray(x).tolist(), "y": np.asarray(y).tolist(), "dash": dash}


def _classification(model: Any, X: Any, y: Any, classes: list[str]) -> list[PlotSpec]:
    y = np.asarray(y)
    pred = model.predict(X)
    scores, kind = metrics.get_scores(model, X)
    cm = m.confusion_matrix(y, pred, labels=np.arange(len(classes)))
    plots = [
        PlotSpec(
            "confusion_matrix",
            "Confusion matrix",
            "heatmap",
            "Predicted",
            "Actual",
            labels=classes,
            z=cm.tolist(),
        )  # fmt: skip
    ]
    if scores is None:
        return plots
    s = np.asarray(scores)
    if s.ndim == 1:  # binary decision values: one column for the positive class
        s = np.column_stack([-s, s])
    shown = [1] if len(classes) == 2 else list(range(len(classes)))
    roc, pr, cal = [], [], []
    for k in shown:
        hit, label = (y == k).astype(int), classes[k]
        fpr, tpr, _ = m.roc_curve(hit, s[:, k])
        prec, rec, _ = m.precision_recall_curve(hit, s[:, k])
        roc.append(_line(f"{label} (AUC {m.auc(fpr, tpr):.3f})", fpr, tpr))
        pr.append(_line(label, rec, prec))
        if kind == "proba":
            frac, mean = calibration_curve(hit, s[:, k], n_bins=10, strategy="quantile")
            cal.append(_line(label, mean, frac))
    diag = _line("chance", [0, 1], [0, 1], dash=True)
    plots += [
        PlotSpec("roc", "ROC curve", "line", "False positive rate", "True positive rate",
                 roc + [diag]),
        PlotSpec("pr", "Precision-recall curve", "line", "Recall", "Precision", pr),
    ]  # fmt: skip
    if cal:
        plots.append(
            PlotSpec("calibration", "Calibration", "line", "Mean predicted probability",
                     "Fraction of positives", cal + [_line("perfect", [0, 1], [0, 1], True)])
        )  # fmt: skip
    return plots


def _regression(model: Any, X: Any, y: Any) -> list[PlotSpec]:
    y, pred = np.asarray(y, dtype=float), np.asarray(model.predict(X), dtype=float)
    res = y - pred
    lo, hi = float(min(y.min(), pred.min())), float(max(y.max(), pred.max()))
    return [
        PlotSpec("predicted_vs_actual", "Predicted vs actual", "scatter", "Actual", "Predicted",
                 [_line("test rows", y, pred), _line("perfect", [lo, hi], [lo, hi], True)]),
        PlotSpec("residual_hist", "Residual distribution", "hist", "Residual (actual - predicted)",
                 "Rows", [{"name": "residuals", "x": res.tolist()}]),
        PlotSpec("residuals_vs_predicted", "Residuals vs predicted", "scatter", "Predicted",
                 "Residual", [_line("test rows", pred, res),
                              _line("zero", [pred.min(), pred.max()], [0, 0], True)]),
    ]  # fmt: skip


def make_plots(
    model: Any, X_test: Any, y_test: Any, task: str, classes: list[str] | None
) -> list[PlotSpec]:
    """`y_test` is numeric for regression and integer labels 0..k-1 for classification."""
    if task == "regression":
        return _regression(model, X_test, y_test)
    return _classification(model, X_test, y_test, classes or [])


def to_plotly(p: PlotSpec) -> go.Figure:
    fig = go.Figure()
    if p.kind == "heatmap":
        fig.add_trace(go.Heatmap(z=p.z, x=p.labels, y=p.labels, colorscale="Blues", showscale=False,
                                 text=p.z, texttemplate="%{text}"))  # fmt: skip
    for s in p.series:
        if p.kind == "hist":
            fig.add_trace(go.Histogram(x=s["x"], name=s["name"], nbinsx=30))
        elif p.kind == "bar":
            fig.add_trace(go.Bar(x=s["x"], y=s["y"], orientation="h", name=s["name"]))
            fig.update_yaxes(autorange="reversed")
        elif s.get("color") is not None:
            marker = {"color": s["color"], "colorscale": "RdBu_r", "size": 5, "opacity": 0.7}
            fig.add_trace(go.Scatter(x=s["x"], y=s["y"], name=s["name"], mode="markers",
                                     marker=marker))  # fmt: skip
        else:
            mode = "markers" if p.kind == "scatter" and not s["dash"] else "lines"
            line = {"dash": "dash", "color": "grey"} if s["dash"] else None
            fig.add_trace(go.Scatter(x=s["x"], y=s["y"], name=s["name"], mode=mode, line=line))
    fig.update_layout(title=p.title, xaxis_title=p.xlabel, yaxis_title=p.ylabel,
                      template="plotly_white")  # fmt: skip
    return fig


def to_png(p: PlotSpec, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(6, 4.5))
    try:
        if p.kind == "heatmap":
            ax.imshow(p.z, cmap="Blues")
            ax.set_xticks(range(len(p.labels)), p.labels, rotation=45, ha="right")
            ax.set_yticks(range(len(p.labels)), p.labels)
            top = max(max(r) for r in p.z) or 1
            for i, row in enumerate(p.z):
                for j, v in enumerate(row):
                    shade = "white" if v > top / 2 else "black"  # readable on dark cells
                    ax.text(j, i, str(v), ha="center", va="center", color=shade)
        for s in p.series:
            if p.kind == "hist":
                ax.hist(s["x"], bins=30)
            elif p.kind == "bar":
                ax.barh(s["y"], s["x"])
                ax.invert_yaxis()
            elif s.get("color") is not None:
                ax.scatter(s["x"], s["y"], c=s["color"], cmap="RdBu_r", s=8, alpha=0.7)
            elif s["dash"]:
                ax.plot(s["x"], s["y"], "--", color="grey", label=s["name"])
            elif p.kind == "scatter":
                ax.scatter(s["x"], s["y"], s=8, alpha=0.5, label=s["name"])
            else:
                ax.plot(s["x"], s["y"], label=s["name"])
        ax.set(title=p.title, xlabel=p.xlabel, ylabel=p.ylabel)
        if p.kind in ("line", "scatter") and any(s.get("color") is None for s in p.series):
            ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(path, dpi=110)
    finally:
        plt.close(fig)


def save_plots(plots: list[PlotSpec], folder: Path) -> list[Path]:
    """Writes `<name>.png` and `<name>.json` per plot."""
    folder.mkdir(parents=True, exist_ok=True)
    out = []
    for p in plots:
        to_png(p, folder / f"{p.name}.png")
        (folder / f"{p.name}.json").write_text(to_plotly(p).to_json(), encoding="utf-8")
        out += [folder / f"{p.name}.png", folder / f"{p.name}.json"]
    return out
