"""Run the stages built so far on a local file: load, profile, clean, split, preprocess, train,
compare, explain, report, package.

    python -m scripts.run_local_pipeline sample_data/telco_churn.csv --target Churn
    python -m scripts.run_local_pipeline data.csv --target y --override SeniorCitizen=categorical
    python -m scripts.run_local_pipeline sample_data/titanic.csv --target Survived -a random_forest

Results go to `--out` (default `runs/local/<file stem>/`): profile.json, cleaned.parquet,
cleaned.csv, audit.json, split_indices.json, resolved_plan.json, results.json,
models/<algorithm>/pipeline.joblib and evaluation/ (leaderboard.csv|json, plots/<algo>/*.png|json).
Algorithms default to the `balanced` preset; each trains once with default parameters, or tunes
with Optuna when `--tune` is given.
`--mlflow-uri` (e.g. `file:./mlruns` or http://localhost:5000) logs every algorithm and trial to
MLflow and registers the best model as `job-<id>-best@champion`.
"""

import argparse
import json
import sys
from pathlib import Path

from automl_forge.core import metrics, registry
from automl_forge.core.agents.cleaner import CleaningError, clean, save_cleaned
from automl_forge.core.agents.evaluator import evaluate, save_leaderboard, save_model_plots
from automl_forge.core.agents.explainer import explain
from automl_forge.core.agents.packager import PackageInput, build_package
from automl_forge.core.agents.preprocessor import preprocess
from automl_forge.core.agents.profiler import ProfileError, TargetError, profile, suggest_task
from automl_forge.core.agents.reporter import ReportInput, generate_report
from automl_forge.core.agents.splitter import SplitError, apply_split, save_split, split
from automl_forge.core.agents.trainer import train_algorithm
from automl_forge.core.eda import run_eda
from automl_forge.core.eda.report import render_report
from automl_forge.core.job_config import preset_algorithms
from automl_forge.core.loaders import (
    InvalidDataError,
    UnsupportedFileError,
    detect_format,
    read_table,
)
from automl_forge.core.planning import PlanValidationError
from automl_forge.core.schemas import (
    CleaningOptions,
    ColumnOverride,
    ExplainabilityOptions,
    OutputOptions,
    PreprocessingOptions,
)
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
    ev = evaluate(runs, y_train, y_test, task_type, metric)
    save_leaderboard(ev, out / "evaluation")
    save_model_plots(runs, X_test, y_test, task_type, out / "evaluation" / "plots")
    exp = explain(
        [i["algorithm_key"] for i in ev.items], runs, X_test, y_test, task_type,
        ExplainabilityOptions(enabled=args.explain != "off", scope=args.explain
                              if args.explain != "off" else "best"),
        out / "explain", seed=args.seed,
    )  # fmt: skip
    if args.mlflow_uri:
        tracker = Tracker(args.mlflow_uri, out.name)
        ids = {r.algorithm: tracker.log_algorithm(r, metric, X_train) for r in runs}
        if ev.best and ids[ev.best]:
            uri = tracker.register_champion(ids[ev.best])
            print(f"mlflow: {tracker.experiment}  champion: {uri}")
    (out / "results.json").write_text(
        json.dumps([r.to_dict() for r in runs], indent=2, default=str), encoding="utf-8"
    )
    print(f"task: {task_type}   shape: {result.shape_before} -> {result.shape_after}")
    for a in result.audit + sp.audit + prep.audit:
        print(f"  [{a.decided_by:6}] {a.stage:10} {a.action:18} {a.column or '-':20} {a.reason}")
    warnings = [w["code"] for w in sp.warnings + prep.plan.warnings]
    print(f"train/test: {len(sp.train_idx)}/{len(sp.test_idx)}   warnings: {warnings}")
    arrow = "higher is better" if ev.greater_is_better else "lower is better"
    print(f"\nleaderboard by CV {metric} ({arrow})")
    print(
        f"{'#':>3} {'algorithm':24}{'cv':>11}{'+-':>10}{'test':>11}"
        f"{'fit s':>8}{'ms/1k':>8}{'trials':>8}"
    )
    f = lambda v, n=4: f"{v:.{n}f}" if v is not None else "-"  # noqa: E731
    for i in ev.items:
        print(
            f"{i['rank']:>3} {i['algorithm_key']:24}{f(i['cv_mean']):>11}{f(i['cv_std']):>10}"
            f"{f(i['test_score']):>11}{f(i['fit_seconds'], 1):>8}"
            f"{f(i['inference_ms_per_1k'], 0):>8}{i['trials_done']:>8}"
        )
    print(f"{'':>3} {'dummy baseline':24}{'':>11}{'':>10}{f(ev.baseline['test_score']):>11}")
    for x in ev.failed:
        print(f"  failed: {x['algorithm_key']}  {x['error']}")
    for w in ev.warnings:
        print(f"  warning [{w['code']}] {w['message']}")
    for ex in exp.explanations:
        print(f"\ntop features: {ex.algorithm} ({ex.method}, {ex.feature_space} columns)")
        for t in ex.top_features[:10]:
            score = t.get("mean_abs_shap", t.get("importance"))
            print(f"  {t['rank']:>2}. {t['feature']:40}{score:.4f}")
        for w in ex.warnings:
            print(f"  warning {w}")
    for a in exp.audit:
        print(f"  [{a.decided_by}] {a.stage} {a.action}: {a.reason}")
    if exp.status == "skipped":
        print(f"\nexplain skipped: {exp.reason}")
    config = {
        "target": args.target, "task_type": task_type, "metric": metric,
        "algorithms": keys, "cv_folds": args.cv_folds, "seed": args.seed,
        "tuning": {"mode": "optuna" if args.tune else "defaults_only",
                   "budget_minutes": args.budget_minutes, "max_trials": args.max_trials},
        "explainability": {"scope": args.explain},
        "cleaning": CleaningOptions().model_dump(mode="json"),
        "preprocessing": PreprocessingOptions().model_dump(mode="json"),
        "column_overrides": {c: o.model_dump(mode="json") for c, o in overrides.items()},
    }  # fmt: skip
    if args.report_formats:
        rep = generate_report(
            ReportInput(
                title=args.file.stem, target=args.target, task_type=task_type, metric=metric,
                config=config, profile=report, plan=prep.plan.to_dict(),
                audit=result.audit + sp.audit + prep.audit, evaluation=ev, explain=exp,
                split={"n_train": len(sp.train_idx), "n_test": len(sp.test_idx)}, seed=args.seed,
                warnings=sp.warnings + prep.plan.warnings,
                eval_plots_dir=out / "evaluation" / "plots",
            ),
            args.report_formats, out / "report",
        )  # fmt: skip
        for f in rep.files:
            print(f"report: {f}")
        for w in rep.warnings:
            print(f"  warning {w}")
    if args.package:
        eda_path = out / "eda_report.html"
        eda_path.write_text(
            render_report(run_eda(df, report, target=args.target, task_type=task_type),
                          args.file.stem, args.target),
            encoding="utf-8",
        )  # fmt: skip
        pkg = build_package(
            PackageInput(
                job_id=out.name, config=config, task_type=task_type, target=args.target,
                output=OutputOptions(report_formats=args.report_formats or ["html"],
                                     include_cleaned_data=not args.no_cleaned_data,
                                     models="all" if args.all_models else "best"),
                metric=metric, cleaning=config["cleaning"], column_types=result.column_types,
                audit=result.audit + sp.audit + prep.audit, plan=prep.plan.to_dict(),
                evaluation=ev, results=runs, X_train=X_train,
                raw_sample=df.drop(columns=[args.target]).head(5), cleaned_df=result.df,
                split_info=out / "split_indices.json", report_dir=out / "report",
                eda_report=eda_path, eval_plots_dir=out / "evaluation" / "plots",
                explain_dir=out / "explain",
            ),
            out,
        )  # fmt: skip
        print(f"\npackage: {pkg.zip_path}  ({len(pkg.entries)} files)\nsha256:  {pkg.sha256}")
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
    ap.add_argument("--explain", choices=["off", "best", "top3"], default="best")
    ap.add_argument(
        "--report-formats",
        default="html,pdf",
        type=lambda v: [x for x in v.split(",") if x],
        help="comma list of html, pdf (default both); empty skips the report",
    )
    ap.add_argument("--no-package", dest="package", action="store_false", help="skip the ZIP")
    ap.add_argument("--all-models", action="store_true", help="put every model in the ZIP")
    ap.add_argument("--no-cleaned-data", action="store_true", help="leave data/ out of the ZIP")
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
