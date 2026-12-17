"""Run the stages built so far on a local file: load, profile, clean, split, preprocess.

    python -m scripts.run_local_pipeline sample_data/telco_churn.csv --target Churn
    python -m scripts.run_local_pipeline data.csv --target y --override SeniorCitizen=categorical

Results go to `--out` (default `runs/local/<file stem>/`): profile.json, cleaned.parquet,
cleaned.csv, audit.json, split_indices.json and resolved_plan.json. Later phases add the rest.
"""

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path

from automl_forge.core.agents.cleaner import CleaningError, clean, save_cleaned
from automl_forge.core.agents.preprocessor import preprocess
from automl_forge.core.agents.profiler import ProfileError, TargetError, profile, suggest_task
from automl_forge.core.agents.splitter import SplitError, apply_split, save_split, split
from automl_forge.core.loaders import (
    InvalidDataError,
    UnsupportedFileError,
    detect_format,
    read_table,
)
from automl_forge.core.planning import PlanValidationError
from automl_forge.core.schemas import ColumnOverride, PreprocessingOptions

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


@dataclass
class _DemoPlugin:
    """Stand-ins for the Phase 9 registry: one scale-sensitive and one tree-like algorithm."""

    key: str
    needs_scaling: bool
    supports_class_weight: bool = True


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
    X_train, _, y_train, _ = apply_split(result.df, args.target, sp)
    types = {c: t for c, t in result.column_types.items() if c in X_train.columns}
    plugins = [_DemoPlugin("linear_demo", True), _DemoPlugin("tree_demo", False)]
    prep = preprocess(
        X_train,
        y_train,
        types,
        task_type,
        PreprocessingOptions(),
        overrides,
        plugins,
        seed=args.seed,
    )
    out.mkdir(parents=True, exist_ok=True)
    (out / "profile.json").write_text(json.dumps(report, default=str), encoding="utf-8")
    save_cleaned(result, out)
    save_split(sp, out)
    (out / "resolved_plan.json").write_text(
        json.dumps(prep.plan.to_dict(), indent=2), encoding="utf-8"
    )
    print(f"task: {task_type}   shape: {result.shape_before} -> {result.shape_after}")
    for a in result.audit + sp.audit + prep.audit:
        print(f"  [{a.decided_by:6}] {a.stage:10} {a.action:18} {a.column or '-':20} {a.reason}")
    warnings = [w["code"] for w in sp.warnings + prep.plan.warnings]
    print(f"train/test: {len(sp.train_idx)}/{len(sp.test_idx)}   warnings: {warnings}")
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
    ap.add_argument("--override", action="append", default=[], metavar="COLUMN=TYPE")
    try:
        return run(ap.parse_args(argv))
    except EXPECTED as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
