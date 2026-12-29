"""Packager agent, stage `package` (AGENTS.md §11, ARCHITECTURE.md §7).

Stages the export folder, proves it works by running `inference/predict.py` from it in a fresh
subprocess, then zips it and returns the SHA-256. The ZIP is self-contained: the pickled pipeline
refers to a few `automl_forge` classes, so the modules they need are vendored into `inference/`.
"""

from __future__ import annotations

import ast
import hashlib
import json
import os
import re
import shutil
import subprocess  # nosec B404 - only runs our own interpreter on our own generated script
import sys
import zipfile
from dataclasses import asdict, dataclass, field
from importlib import metadata
from pathlib import Path
from typing import Any

import pandas as pd
import structlog
import yaml  # type: ignore[import-untyped]

import automl_forge
from automl_forge.core.agents.evaluator import Evaluation
from automl_forge.core.agents.trainer import ModelResult
from automl_forge.core.export import write_csv_safe
from automl_forge.core.schemas import OutputOptions

log = structlog.get_logger()
PKG_ROOT = Path(automl_forge.__file__).resolve().parent
TEMPLATES = PKG_ROOT / "core" / "templates" / "inference"
NOTEBOOK = PKG_ROOT / "core" / "templates" / "notebook.ipynb"  # generic: reads this ZIP's files
VENDOR_ALWAYS = [  # predict.py imports them
    "automl_forge.core.transformers.category_text",
    "automl_forge.core.transformers.datetime_features",
]
ALWAYS_PINNED = ("pandas", "numpy", "scikit-learn", "scipy", "joblib")
SELFTEST_TIMEOUT = 120
MAX_CATEGORIES = 50


class PackageError(RuntimeError):
    """The export could not be built or failed its self-test."""


@dataclass
class PackageInput:
    job_id: str
    config: dict[str, Any]  # the Menu Card choices (JobConfig-shaped)
    output: OutputOptions
    task_type: str
    target: str
    metric: str
    cleaning: dict[str, Any]  # CleaningOptions as a dict
    column_types: dict[str, str]  # cleaned feature columns -> numeric | categorical | boolean
    audit: list[Any]  # cleaning audit entries (AuditEntry or dict)
    plan: dict[str, Any]
    evaluation: Evaluation
    results: list[ModelResult]
    X_train: pd.DataFrame  # the cleaned feature table the pipeline was trained on
    raw_sample: pd.DataFrame  # a few raw rows (no target) for the self-test
    cleaned_df: pd.DataFrame | None = None  # with target; only used if include_cleaned_data
    split_info: Path | None = None  # split_indices.json
    report_dir: Path | None = None  # holds report.html/pdf and model_card.md
    eda_report: Path | None = None
    eval_plots_dir: Path | None = None  # evaluation/plots/<algorithm>/*.png
    explain_dir: Path | None = None  # explain/<algorithm>/plots/*.png


@dataclass
class PackageResult:
    zip_path: Path
    sha256: str
    entries: list[str] = field(default_factory=list)


# ---- vendoring ---------------------------------------------------------------------------------
def _module_file(module: str) -> Path | None:
    p = PKG_ROOT.parent.joinpath(*module.split("."))
    f = p.with_suffix(".py")
    return f if f.is_file() else None  # packages (__init__) are replaced by empty ones


def _closure(roots: list[str]) -> tuple[dict[str, Path], set[str]]:
    """`automl_forge` modules reachable from `roots`, and the third-party packages they import."""
    seen: dict[str, Path] = {}
    third: set[str] = set()
    todo = list(roots)
    while todo:
        mod = todo.pop()
        f = None if mod in seen else _module_file(mod)
        if f is None:
            continue
        seen[mod] = f
        for n in ast.walk(ast.parse(f.read_text(encoding="utf-8"))):
            names: list[str] = []
            if isinstance(n, ast.Import):
                names = [a.name for a in n.names]
            elif isinstance(n, ast.ImportFrom) and n.module and n.level == 0:
                names = [n.module, *(f"{n.module}.{a.name}" for a in n.names)]
            for x in names:
                if x.split(".")[0] == "automl_forge":
                    todo.append(x)
                elif x.split(".")[0] not in sys.stdlib_module_names:
                    third.add(x.split(".")[0])
    return seen, third


def _pickled_modules(models: list[Path]) -> tuple[list[str], set[str]]:
    """`automl_forge` modules and third-party packages a model pickle refers to."""
    mods: set[str] = set()
    libs: set[str] = set()
    for m in models:
        data = m.read_bytes()
        mods |= {x.decode() for x in re.findall(rb"automl_forge[\w.]*", data)}
        # a class is stored as its module and its name, so a new plugin's library is found too
        refs = re.findall(rb"\x8c.([\w.]+)\x94\x8c.[\w.]+\x94\x93", data, re.DOTALL)
        libs |= {x.decode().split(".")[0] for x in refs}
    return sorted(mods), libs - {"automl_forge"}


def vendor(stage: Path, models: list[Path]) -> set[str]:
    """Copies the needed `automl_forge` modules into `stage/inference/automl_forge`. Returns the
    third-party distribution names they and the pickles need."""
    mods, libs = _pickled_modules(models)
    files, third = _closure([*mods, *VENDOR_ALWAYS])
    for mod, f in files.items():
        dest = stage / "inference" / Path(*mod.split(".")).with_suffix(".py")
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(f, dest)
        parent = dest.parent
        while parent != stage / "inference":  # empty __init__ files: no registry side effects
            (parent / "__init__.py").touch()
            parent = parent.parent
    known = metadata.packages_distributions()  # sklearn -> scikit-learn; nothing for the stdlib
    return {known[x][0] for x in third | libs if x in known}


def _requirements(dists: set[str]) -> str:
    lines = []
    for d in sorted({*ALWAYS_PINNED, *dists}):
        try:
            lines.append(f"{d}=={metadata.version(d)}")
        except metadata.PackageNotFoundError:
            log.warning("unpinned_requirement", dist=d)
            lines.append(d)
    return "\n".join(lines) + "\n"


def _entry(a: Any) -> dict[str, Any]:
    return a if isinstance(a, dict) else asdict(a)


# ---- schema, config, readme ---------------------------------------------------------------------
def build_schema(p: PackageInput) -> dict[str, Any]:
    """What the user must supply (`raw_columns`), what the model sees (`model_columns`), and the
    stateless cleaning `predict.py` repeats on new rows."""
    audit = [_entry(a) for a in p.audit]
    numeric_text = [a["column"] for a in audit if a["action"] == "coerce_numeric"]
    numeric_text += [
        a["column"]
        for a in audit
        if a["action"] == "set_type" and a["params"].get("to") == "numeric"
    ]
    datetime = {
        a["column"]: [c[len(a["column"]) + 1 :] for c in a["params"]["columns"]]
        for a in audit
        if a["action"] == "datetime_features"
    }
    derived = {
        c for a in audit if a["action"] == "datetime_features" for c in a["params"]["columns"]
    }
    model_cols = []
    for c in p.X_train.columns:
        s = p.X_train[c]
        col: dict[str, Any] = {"name": c, "type": p.column_types.get(c, "numeric")}
        if col["type"] != "numeric":
            cats = sorted(map(str, s.dropna().unique()))
            col["categories"] = cats[:MAX_CATEGORIES] if len(cats) <= MAX_CATEGORIES else None
        else:
            col["min"], col["max"] = float(s.min()), float(s.max())
        model_cols.append(col)
    raw = [{**c, "name": c["name"]} for c in model_cols if c["name"] not in derived]
    # what a value was in training decides how predict.py reads it, not what it looks like there
    plain = [c["name"] for c in raw if c["type"] != "boolean"]  # BooleanMapper reads any spelling
    numbers = [c for c in plain if pd.api.types.is_numeric_dtype(p.X_train[c])]
    text = [c for c in plain if pd.api.types.infer_dtype(p.X_train[c], skipna=True) == "string"]
    raw += [{"name": c, "type": "datetime"} for c in datetime]
    tokens = (
        p.cleaning.get("missing_tokens", [])
        if p.cleaning.get("normalize_missing_tokens", True)
        else []
    )  # noqa: E501
    best = next((r for r in p.results if r.algorithm == p.evaluation.best), None)
    return {
        "task_type": p.task_type, "target": p.target, "classes": best.classes if best else None,
        "model_columns": model_cols, "raw_columns": raw,
        "cleaning": {
            "missing_tokens": tokens,
            # the target and dropped columns are coerced too, but no new file has to hold them
            "numeric_text_columns": sorted(set(numeric_text) & {c["name"] for c in raw}),
            "number_columns": numbers,
            "text_columns": text,
            "read_as_text": [c for c in text if p.raw_sample[c].dtype == object],  # codes: 00501
            "datetime_columns": datetime,
            "datetime_formats": {
                a["column"]: a["params"].get("format")
                for a in audit
                if a["action"] == "datetime_features"
            },
        },
    }  # fmt: skip


def _config_yaml(p: PackageInput, requirements: str) -> str:
    doc = {
        "job_id": p.job_id,
        "note": "The choices this run used (Menu Card) and what the pipeline resolved.",
        "config": p.config,
        "resolved_plan": p.plan,
        "library_versions": dict(line.split("==") for line in requirements.split() if "==" in line),
    }
    return str(yaml.safe_dump(json.loads(json.dumps(doc, default=str)), sort_keys=False))


README = """AutoML Forge export: {job_id}
{rule}

notebook.ipynb               the run as a Jupyter notebook (only if the cleaned data is included)
model/best_pipeline.joblib   the trained model: preprocessing + {best}, one object
model/feature_schema.json    input columns, types and allowed categories
model/metrics.json           scores (CV and the held-out test split)
inference/predict.py         python predict.py --input new.csv --output preds.csv
inference/app.py             minimal prediction server (pip install fastapi uvicorn)
inference/requirements.txt   the library versions used in training (Python {py})
reports/                     report, cleaning log, plan, leaderboard, plots
config.yaml                  every setting of this run

Quick start
  python -m venv venv && venv/bin/pip install -r inference/requirements.txt
  cd inference && ../venv/bin/python predict.py --input new.csv --output preds.csv

Repeat this run (in the AutoML Forge project)
  python -m automl_forge.orchestration.flows --local your_file.csv --config config.yaml

PRIVACY
{privacy}

SECURITY WARNING
.joblib files are Python pickles. Loading a pickle can run any code it contains.
Only load model files you made yourself or got from someone you trust.
"""


WITH_DATA = """data/ and reports/eda_report.html hold rows of your data. To leave both out, turn off
"Put the cleaned data in the ZIP"."""
WITHOUT_DATA = """This ZIP was made without the data, the notebook and the EDA report. What the
model learned is still here: knn and svm models and KNN imputation keep training rows inside the
model file, feature_schema.json lists category names and the lowest and highest numbers, and some
plots show one dot per test row."""


def _readme(p: PackageInput) -> str:
    py = f"{sys.version_info.major}.{sys.version_info.minor}"
    title = f"AutoML Forge export: {p.job_id}"
    privacy = WITH_DATA if p.output.include_cleaned_data else WITHOUT_DATA
    return README.format(
        job_id=p.job_id, rule="=" * len(title), best=p.evaluation.best, py=py, privacy=privacy
    )


# ---- staging -----------------------------------------------------------------------------------
def _copy(src: Path | None, dest: Path) -> None:
    if src and src.is_file():
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dest)


def _stage(p: PackageInput, stage: Path) -> list[Path]:
    """Writes the whole layout. Returns the model files vendoring must inspect."""
    best = next((r for r in p.results if r.algorithm == p.evaluation.best and r.model_path), None)
    if best is None or best.model_path is None:
        raise PackageError("there is no successful model to export")
    model = stage / "model"
    _copy(Path(best.model_path), model / "best_pipeline.joblib")
    models = [model / "best_pipeline.joblib"]
    if p.output.models == "all":
        for r in p.results:
            if r.status == "succeeded" and r.model_path:
                _copy(Path(r.model_path), model / "all" / f"{r.algorithm}.joblib")
    schema = build_schema(p)
    (model / "feature_schema.json").write_text(json.dumps(schema, indent=2), encoding="utf-8")
    metrics_doc = {
        "metric": p.metric,
        "best": p.evaluation.best,
        "evaluation": p.evaluation.to_dict(),
    }
    (model / "metrics.json").write_text(
        json.dumps(metrics_doc, indent=2, default=str), encoding="utf-8"
    )
    _copy(p.report_dir / "model_card.md" if p.report_dir else None, model / "model_card.md")

    reports = stage / "reports"
    if p.report_dir:
        for fmt in p.output.report_formats:
            _copy(p.report_dir / f"report.{fmt}", reports / f"final_report.{fmt}")
    if p.output.include_eda_report and p.output.include_cleaned_data:  # its charts hold raw values
        _copy(p.eda_report, reports / "eda_report.html")
    reports.mkdir(exist_ok=True)
    (reports / "cleaning_audit_log.json").write_text(
        json.dumps([_entry(a) for a in p.audit], indent=2, default=str),
        encoding="utf-8",
    )
    (reports / "resolved_plan.json").write_text(json.dumps(p.plan, indent=2), encoding="utf-8")
    _write_leaderboard(p, reports / "leaderboard.csv")
    for src, prefix in ((p.eval_plots_dir, ""), (p.explain_dir, "shap_")):
        folder = src / p.evaluation.best if src and p.evaluation.best else None
        folder = folder / "plots" if folder and prefix else folder
        for png in sorted(folder.glob("*.png")) if folder and folder.is_dir() else []:
            _copy(png, reports / "plots" / f"{prefix}{png.name}")

    if p.output.include_cleaned_data and p.cleaned_df is not None:
        (stage / "data").mkdir()
        write_csv_safe(p.cleaned_df, stage / "data" / "cleaned_dataset.csv")
        _copy(p.split_info, stage / "data" / "split_info.json")
        _copy(NOTEBOOK, stage / "notebook.ipynb")  # reads data/

    for name in ("predict.py", "app.py", "Dockerfile"):
        _copy(TEMPLATES / name, stage / "inference" / name)
    dists = vendor(stage, models)
    reqs = _requirements(dists)
    (stage / "inference" / "requirements.txt").write_text(reqs, encoding="utf-8")
    (stage / "config.yaml").write_text(_config_yaml(p, reqs), encoding="utf-8")
    (stage / "README.txt").write_text(_readme(p), encoding="utf-8")
    return models


def _write_leaderboard(p: PackageInput, path: Path) -> None:
    from automl_forge.core.agents.evaluator import save_leaderboard

    save_leaderboard(p.evaluation, path.parent)  # writes leaderboard.csv and leaderboard.json
    (path.parent / "leaderboard.json").unlink()


# ---- self-test ---------------------------------------------------------------------------------
def self_test(stage: Path, raw_sample: pd.DataFrame, task_type: str) -> pd.DataFrame:
    """Runs `inference/predict.py` from the staged folder in a fresh subprocess on raw rows."""
    rows = raw_sample.head(5)
    work = stage.parent / "selftest"
    work.mkdir(exist_ok=True)
    rows.to_csv(work / "in.csv", index=False)
    env = {**os.environ, "AUTOML_SELFTEST": "1", "PYTHONUTF8": "1"}
    cmd = [sys.executable, "-s", str(stage / "inference" / "predict.py"),
           "--input", str(work / "in.csv"), "--output", str(work / "out.csv")]  # fmt: skip
    try:
        run = subprocess.run(  # noqa: S603  # nosec B603 - our interpreter, our script, no shell
            cmd, cwd=work, env=env, capture_output=True, text=True, timeout=SELFTEST_TIMEOUT
        )
    except subprocess.TimeoutExpired as exc:
        raise PackageError(f"self-test timed out after {SELFTEST_TIMEOUT}s") from exc
    if run.returncode != 0:
        raise PackageError(f"self-test failed: {(run.stderr or run.stdout)[-800:]}")
    out = pd.read_csv(work / "out.csv")
    if len(out) != len(rows) or out["prediction"].isna().any():
        raise PackageError(f"self-test gave {len(out)} rows for {len(rows)}, or empty predictions")
    proba = [c for c in out.columns if c.startswith("proba_")]
    if proba and not ((out[proba].sum(axis=1) - 1).abs() < 1e-6).all():
        raise PackageError("self-test probabilities do not sum to 1")
    return out


# ---- zip ---------------------------------------------------------------------------------------
def build_package(p: PackageInput, out_dir: Path) -> PackageResult:
    """Stages, self-tests and zips `automl_run_<job_id>.zip` into `out_dir`."""
    if not re.fullmatch(r"[\w.-]{1,64}", p.job_id):
        raise PackageError(f"unsafe job id {p.job_id!r}")
    out_dir = out_dir.resolve()  # the self-test runs from another folder
    out_dir.mkdir(parents=True, exist_ok=True)
    root = out_dir / f"_stage_{p.job_id}"
    shutil.rmtree(root, ignore_errors=True)
    stage = root / f"automl_run_{p.job_id}"
    stage.mkdir(parents=True)
    try:
        _stage(p, stage)
        self_test(stage, p.raw_sample, p.task_type)
        zip_path = out_dir / f"automl_run_{p.job_id}.zip"
        entries = []
        with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as z:
            for f in sorted(stage.rglob("*")):
                if f.is_file() and "__pycache__" not in f.parts:
                    entries.append(f.relative_to(stage).as_posix())
                    z.write(f, entries[-1])
        sha = hashlib.sha256(zip_path.read_bytes()).hexdigest()
        (out_dir / f"{zip_path.name}.sha256").write_text(
            f"{sha}  {zip_path.name}\n", encoding="utf-8"
        )
        return PackageResult(zip_path, sha, entries)
    finally:
        shutil.rmtree(root, ignore_errors=True)
