"""Run the pipeline stages built so far on a local file: load -> profile -> clean.

    python -m scripts.run_local_pipeline sample_data/telco_churn.csv --target Churn
    python -m scripts.run_local_pipeline data.csv --target y --override SeniorCitizen=categorical

Results go to `--out` (default `runs/local/<file stem>/`): profile.json, cleaned.parquet,
cleaned.csv and audit.json. Later phases add the remaining stages.
"""

import argparse
import json
import sys
from pathlib import Path

from automl_forge.core.agents.cleaner import CleaningError, clean, save_cleaned
from automl_forge.core.agents.profiler import ProfileError, TargetError, profile, suggest_task
from automl_forge.core.loaders import (
    InvalidDataError,
    UnsupportedFileError,
    detect_format,
    read_table,
)
from automl_forge.core.schemas import ColumnOverride


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("file", type=Path)
    ap.add_argument("--target", required=True)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--override", action="append", default=[], metavar="COLUMN=TYPE")
    args = ap.parse_args(argv)
    out = args.out or Path("runs/local") / args.file.stem
    try:
        overrides = {}
        for item in args.override:
            col, _, kind = item.partition("=")
            overrides[col] = ColumnOverride(type=kind)
        df = read_table(
            args.file, detect_format(args.file, args.file.name), max_rows=1_000_000, max_cols=500
        )
        report = profile(df)
        task = suggest_task(df[args.target]) if args.target in df.columns else {}
        result = clean(df, args.target, overrides=overrides)
    except (
        UnsupportedFileError,
        InvalidDataError,
        ProfileError,
        TargetError,
        CleaningError,
        ValueError,
    ) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    out.mkdir(parents=True, exist_ok=True)
    (out / "profile.json").write_text(json.dumps(report, default=str), encoding="utf-8")
    save_cleaned(result, out)
    print(f"task: {task.get('task_type')}   shape: {result.shape_before} -> {result.shape_after}")
    for a in result.audit:
        print(f"  [{a.decided_by:6}] {a.action:18} {a.column or '-':20} {a.reason}")
    print(f"written to {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
