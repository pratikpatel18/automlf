"""Reporter agent, stage `report` (AGENTS.md §10).

Renders `report.html` (and `report.pdf` through WeasyPrint) plus `model_card.md` from what the
earlier stages produced. Everything in the HTML is autoescaped: column names and values come
from the user's file. Charts are the PNGs the evaluator and explainer already wrote, embedded as
data URIs, so the file is self-contained and needs no JavaScript (WeasyPrint cannot run any)."""

from __future__ import annotations

import base64
import platform
import sys
from dataclasses import asdict, dataclass, field, is_dataclass
from datetime import UTC, datetime
from importlib import metadata
from pathlib import Path
from typing import Any

import structlog
from jinja2 import Environment, FileSystemLoader, select_autoescape

from automl_forge.core.agents.evaluator import Evaluation
from automl_forge.core.agents.explainer import ExplainResult
from automl_forge.core.context import AuditEntry

log = structlog.get_logger()
_TEMPLATES = Path(__file__).resolve().parent.parent / "templates"
LIBS = ("scikit-learn", "xgboost", "lightgbm", "optuna", "shap", "pandas", "numpy", "mlflow-skinny")
EVAL_PLOTS = {
    "confusion_matrix": "Confusion matrix", "roc": "ROC curve", "pr": "Precision-recall",
    "calibration": "Calibration", "predicted_vs_actual": "Predicted vs actual",
    "residual_hist": "Residual distribution", "residuals_vs_predicted": "Residuals vs predicted",
}  # fmt: skip
EXPLAIN_PLOTS = {"global_bar": "Global importance", "beeswarm": "SHAP values per row"}


def _num(v: Any, digits: int = 4) -> str:
    return "-" if v is None else f"{v:.{digits}f}"


def _env(html: bool) -> Environment:
    loader = FileSystemLoader(_TEMPLATES)
    if html:
        env = Environment(loader=loader, autoescape=select_autoescape(default=True))
    else:  # markdown output, not HTML
        env = Environment(loader=loader, autoescape=False)  # noqa: S701  # nosec B701 - markdown, not HTML
    env.filters["num"] = _num
    return env


@dataclass
class ReportInput:
    title: str
    target: str
    task_type: str
    metric: str
    config: dict[str, Any]  # the Menu Card choices that applied
    profile: dict[str, Any]
    plan: dict[str, Any]
    audit: list[AuditEntry | dict[str, Any]]
    evaluation: Evaluation
    explain: ExplainResult
    split: dict[str, int]  # n_train, n_test
    seed: int
    warnings: list[dict[str, Any]] = field(default_factory=list)  # data / split / plan warnings
    eval_plots_dir: Path | None = None  # evaluation/plots, holding <algorithm>/<plot>.png


@dataclass
class ReportResult:
    files: list[Path] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    audit: list[AuditEntry] = field(default_factory=list)


def _flatten(d: Any, prefix: str = "") -> list[tuple[str, str]]:
    if isinstance(d, dict):
        return [row for k, v in d.items() for row in _flatten(v, f"{prefix}{k}.")]
    shown = ", ".join(map(str, d)) if isinstance(d, list | tuple) else str(d)
    return [(prefix.rstrip("."), shown or "-")]


def _decision(x: Any) -> str:
    if not isinstance(x, dict):
        return "-"
    return f"{x['value']}{' (you)' if x.get('by') == 'user' else ''}"


def _data_uri(path: Path) -> str:
    return "data:image/png;base64," + base64.b64encode(path.read_bytes()).decode()


def _images(folder: Path | None, names: dict[str, str]) -> list[tuple[str, str]]:
    if folder is None:
        return []
    return [(title, _data_uri(folder / f"{k}.png")) for k, title in names.items()
            if (folder / f"{k}.png").exists()]  # fmt: skip


def _versions() -> list[tuple[str, str]]:
    out = []
    for lib in LIBS:
        try:
            out.append((lib, metadata.version(lib)))
        except metadata.PackageNotFoundError:
            out.append((lib, "not installed"))
    return out


def build_context(inp: ReportInput) -> dict[str, Any]:
    ev = inp.evaluation
    best = ev.items[0] if ev.items else None
    plan_columns = [
        {"name": c["name"], "type": c["type"], "imputation": _decision(c.get("imputation")),
         "indicator": _decision(c.get("indicator")), "skew": _decision(c.get("skew")),
         "encoding": _decision(c.get("encoding"))}
        for c in inp.plan.get("columns", {}).values()
    ]  # fmt: skip
    plan_pipelines = [
        {"algorithm": algo, **{k: _decision(p.get(k)) for k in ("scaling", "imbalance",
         "feature_selection", "pca", "target_transform")}}
        for algo, p in inp.plan.get("pipelines", {}).items()
    ]  # fmt: skip
    explain_images = {
        ex.algorithm: _images(
            next((Path(f).parent for f in ex.files if f.endswith("global_bar.png")), None),
            EXPLAIN_PLOTS,
        )
        for ex in inp.explain.explanations
    }
    return {
        "title": inp.title, "target": inp.target, "task_type": inp.task_type,
        "metric": inp.metric, "generated": datetime.now(UTC).strftime("%Y-%m-%d %H:%M UTC"),
        "best": best, "evaluation": ev.to_dict(), "profile": inp.profile, "split": inp.split,
        "config_rows": _flatten(inp.config), "plan_columns": plan_columns,
        "plan_pipelines": plan_pipelines,
        "audit": [asdict(a) if is_dataclass(a) else a for a in inp.audit],
        "all_warnings": inp.warnings + [w for w in ev.warnings if w not in inp.warnings],
        "eval_images": _images(
            inp.eval_plots_dir / ev.best if inp.eval_plots_dir and ev.best else None, EVAL_PLOTS
        ),
        "explanations": inp.explain.explanations, "explain_images": explain_images,
        "explain_reason": inp.explain.reason or "no explanation was produced",
        "repro": {"seed": inp.seed},
        "repro_rows": [("Seed", inp.seed), ("Python", sys.version.split()[0]),
                       ("Platform", platform.platform()), *_versions()],
    }  # fmt: skip


def render_html(inp: ReportInput) -> str:
    return _env(True).get_template("report.html.j2").render(**build_context(inp))


def render_model_card(inp: ReportInput) -> str:
    # shortcut: markdown is not escaped, so a column named like markdown syntax renders as such
    return _env(False).get_template("model_card.md.j2").render(**build_context(inp))


def _write_pdf(html: str, path: Path) -> str | None:
    """None on success, else why there is no PDF."""
    try:
        from weasyprint import HTML  # imported here: it loads native GTK libraries

        HTML(string=html).write_pdf(path)
        return None
    except Exception as exc:  # missing GTK3/Pango (OSError) or a library mismatch: PDF is optional
        return f"{type(exc).__name__}: {str(exc)[:200]}"


def generate_report(inp: ReportInput, formats: list[str], out_dir: Path) -> ReportResult:
    """Writes `model_card.md` always, `report.html` / `report.pdf` per `formats` (the PDF is
    built from the HTML). A PDF that cannot be built is reported, never raised."""
    out_dir.mkdir(parents=True, exist_ok=True)
    res = ReportResult()
    html = render_html(inp)
    if "html" in formats:
        (out_dir / "report.html").write_text(html, encoding="utf-8")
        res.files.append(out_dir / "report.html")
    if "pdf" in formats:
        err = _write_pdf(html, out_dir / "report.pdf")
        if err is None:
            res.files.append(out_dir / "report.pdf")
        else:
            res.warnings.append(f"PDF not produced: {err}")
            reason = f"PDF report skipped: {err}"
            res.audit.append(
                AuditEntry("report", "pdf_unavailable", None, "system", reason, {"format": "pdf"})
            )
            log.warning("pdf_unavailable", error=err)
    (out_dir / "model_card.md").write_text(render_model_card(inp), encoding="utf-8")
    res.files.append(out_dir / "model_card.md")
    return res
