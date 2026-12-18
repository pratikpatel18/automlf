"""Run the stages built so far on a local file: load, profile, clean, split, preprocess, train.

    python -m scripts.run_local_pipeline sample_data/telco_churn.csv --target Churn
    python -m scripts.run_local_pipeline data.csv --target y --override SeniorCitizen=categorical
    python -m scripts.run_local_pipeline sample_data/titanic.csv --target Survived -a random_forest

Results go to `--out` (default `runs/local/<file stem>/`): profile.json, cleaned.parquet,
cleaned.csv, audit.json, split_indices.json, resolved_plan.json, results.json and
models/<algorithm>/pipeline.joblib. Algorithms default to the `balanced` preset; each trains
once with default parameters, or tunes with Optuna when `--tune` is given.
`--mlflow-uri` (e.g. `file:./mlruns` or http://localhost:5000) logs every algorithm and trial to
MLflow and registers the best model as `job-<id>-best@champion`.
"""

import argparse
import json
import sys
from pathlib import Path

from automl_forge.core import metrics, registry
from automl_forge.core.agents.cleaner import CleaningError, clean, save_cleaned
from automl_forge.core.agents.preprocessor import preprocess
from automl_forge.core.agents.profiler import ProfileError, TargetError, profile, suggest_task
from automl_forge.core.agents.splitter import SplitError, apply_split, save_split, split
from automl_forge.core.agents.trainer import train_algorithm
from automl_forge.core.job_config import preset_algorithms
from automl_forge.core.loaders import (
    InvalidDataError,
    UnsupportedFileError,
    detect_format,
    read_table,
)
from automl_forge.core.planning import PlanValidationError
from automl_forge.core.schemas import ColumnOverride, PreprocessingOptions
from automl_forge.core.tuning import TuningSpec, per_algorithm_timeout
from automl_forge.tracking.mlflow_client import Tracker

EXPECTED = (
    UnsupportedFileError,
    InvalidDataError,
    ProfileError,
    TargetError,
    CleaningError,
    SplitError,
    PlanValidationError,
    ValueError,
)


def run(args: argparse.Namespace) -> int:
    out = args.out or Path("runs/local") / args.file.stem
    overrides = {}
    for item in args.override:
        col, _, kind = item.partition("=")
        overrides[col] = ColumnOverride(type=kind)  # type: ignore[arg-type]
    fmt = detect_format(args.file, args.file.name)
    df = read_table(args.file, fmt, max_rows=1_000_000, max_cols=500)
    report = profile(df)
    task_type = suggest_task(df[args.target])["task_type"]
    result = clean(df, args.target, overrides=overrides)
    sp = split(result.df, args.target, task_type, seed=args.seed)
    test_part = apply_split(result.df, args.target, sp)
    X_train, y_train = test_part[0], test_part[2]
    types = {c: t for c, t in result.column_types.items() if c in X_train.columns}
    keys = args.algorithm or preset_algorithms("balanced", task_type)
    plugins = [registry.get(k) for k in keys]
    prep = preprocess(
        X_train,
        y_train,
        types,
        task_type,
        PreprocessingOptions(),
        overrides,
        plugins,
        cv_folds=args.cv_folds,
        seed=args.seed,
    )
    out.mkdir(parents=True, exist_ok=True)
    (out / "profile.json").write_text(json.dumps(report, default=str), encoding="utf-8")
    save_cleaned(result, out)
    save_split(sp, out)
    (out / "resolved_plan.json").write_text(
        json.dumps(prep.plan.to_dict(), indent=2), encoding="utf-8"
    )
    metric = args.metric or metrics.default_metric(task_type)
    X_test, y_test = test_part[1], test_part[3]
    spec = None
    if args.tune:
        seconds = per_algorithm_timeout(args.budget_minutes, len(plugins), 2)
        spec = TuningSpec("optuna", seconds, args.max_trials)
    runs = [
        train_algorithm(
            p, prep.make_pipeline, X_train, y_train, X_test, y_test, task_type,
            metric=metric, cv_folds=args.cv_folds, seed=args.seed,
            out_dir=out / "models", tuning=spec,
        )
        for p in plugins
    ]  # fmt: skip
    if args.mlflow_uri:
        tracker = Tracker(args.mlflow_uri, out.name)
        ids = {r.algorithm: tracker.log_algorithm(r, metric, X_train) for r in runs}
        ok = [r for r in runs if r.cv_mean is not None and ids[r.algorithm]]
        if (
            ok
        ):  # Phase 14's evaluator replaces this naive "best CV" pick (and handles lower-is-better)
            sign = 1 if metrics.get(metric).greater_is_better else -1
            best = max(ok, key=lambda r: sign * r.cv_mean)
            uri = tracker.register_champion(ids[best.algorithm])
            print(f"mlflow: {tracker.experiment}  champion: {uri}")
    (out / "results.json").write_text(
        json.dumps([r.to_dict() for r in runs], indent=2, default=str), encoding="utf-8"
    )
    print(f"task: {task_type}   shape: {result.shape_before} -> {result.shape_after}")
    for a in result.audit + sp.audit + prep.audit:
        print(f"  [{a.decided_by:6}] {a.stage:10} {a.action:18} {a.column or '-':20} {a.reason}")
    warnings = [w["code"] for w in sp.warnings + prep.plan.warnings]
    print(f"train/test: {len(sp.train_idx)}/{len(sp.test_idx)}   warnings: {warnings}")
    print(
        f"\n{'algorithm':24}{'cv ' + metric:>14}{'test ' + metric:>14}"
        f"{'fit s':>8}{'ms/1k':>8}{'trials':>8}  status"
    )
    for r in runs:
        cv = f"{r.cv_mean:.4f}" if r.cv_mean is not None else "-"
        test = r.test_metrics.get(metric)
        t = f"{test:.4f}" if test is not None else "-"
        fit = f"{r.fit_seconds:.1f}" if r.fit_seconds else "-"
        lat = f"{r.latency_ms_per_1000:.0f}" if r.latency_ms_per_1000 else "-"
        print(
            f"{r.algorithm:24}{cv:>14}{t:>14}{fit:>8}{lat:>8}{r.n_trials:>8}"
            f"  {r.status} {r.error or ''}"
        )
    print(f"written to {out}")
    return 0


def main(argv: list[str] | None = None) -> int:
    doc = __doc__ or ""
    ap = argparse.ArgumentParser(
        description=doc, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("file", type=Path)
    ap.add_argument("--target", required=True)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("-a", "--algorithm", action="append", metavar="KEY", help="repeatable")
    ap.add_argument("--metric")
    ap.add_argument("--tune", action="store_true", help="Optuna instead of defaults only")
    ap.add_argument("--mlflow-uri", help="log to MLflow, e.g. file:./mlruns")
    ap.add_argument("--budget-minutes", type=int, default=10)
    ap.add_argument("--max-trials", type=int, default=50)
    ap.add_argument("--cv-folds", type=int, default=5, choices=[3, 5, 10])
    ap.add_argument("--override", action="append", default=[], metavar="COLUMN=TYPE")
    try:
        return run(ap.parse_args(argv))
    except EXPECTED as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
