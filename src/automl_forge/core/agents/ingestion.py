"""Stage `load`: exclusions, sampling, integer downcast (AGENTS.md §2)."""

from collections.abc import Sequence

import pandas as pd

from automl_forge.core.context import AuditEntry

MIN_CLASS_ROWS = 20  # after a 40% test split still enough for 10 folds (V-03)


def ingest(
    df: pd.DataFrame,
    *,
    target: str,
    exclude_columns: Sequence[str] = (),
    sample_rows: int | None = None,
    stratify: bool = False,
    seed: int = 42,
    max_rows: int = 1_000_000,
    max_cols: int = 500,
) -> tuple[pd.DataFrame, list[AuditEntry]]:
    """Returns a new frame (the input is never modified) and the audit entries."""
    if target not in df.columns:
        raise ValueError(f"Target column '{target}' not found")
    if len(df) > max_rows or df.shape[1] > max_cols:
        raise ValueError(f"Dataset exceeds the limits ({max_rows} rows, {max_cols} columns)")
    exclude = list(dict.fromkeys(exclude_columns))
    if unknown := [c for c in exclude if c not in df.columns]:
        raise ValueError(f"Cannot exclude unknown columns: {unknown}")
    if target in exclude:
        raise ValueError("The target column cannot be excluded")

    audit: list[AuditEntry] = []
    out = df.reset_index(drop=True)
    if exclude:
        out = out.drop(columns=exclude)
        audit += [
            AuditEntry("load", "exclude_column", c, "user", "Excluded by user") for c in exclude
        ]

    if sample_rows and len(out) > sample_rows:
        before = len(out)
        out = take_sample(out, target, sample_rows, stratify, seed)
        kind = "stratified" if stratify else "random"
        audit.append(
            AuditEntry(
                "load",
                "sample_rows",
                None,
                "user",
                f"Kept {len(out)} of {before} rows ({kind} sample)",
                {"sample_rows": sample_rows, "stratified": stratify, "seed": seed},
                before - len(out),
            )
        )

    out = out.copy(deep=False)  # so downcasting below never touches the caller's frame
    n = 0
    for c in out.columns:
        kind = out[c].dtype.kind
        if kind in "iu":
            small = pd.to_numeric(out[c], downcast="unsigned" if kind == "u" else "integer")
            if small.dtype != out[c].dtype:
                out[c] = small
                n += 1
    if n:  # floats stay float64: a lossy downcast would shift scores and break reproducibility
        audit.append(
            AuditEntry("load", "downcast", None, "system", f"Downcast {n} integer columns")
        )
    return out.reset_index(drop=True), audit


def take_sample(df: pd.DataFrame, target: str, n: int, stratify: bool, seed: int) -> pd.DataFrame:
    """About `n` random rows. Stratified: every class keeps its share, and a rare one at least
    `MIN_CLASS_ROWS` rows (or all it has), so that sampling never makes a class untrainable."""
    if not stratify:
        return df.sample(n=n, random_state=seed).sort_index()
    frac = n / len(df)
    parts = [
        g.sample(n=min(len(g), max(MIN_CLASS_ROWS, round(len(g) * frac))), random_state=seed)
        for _, g in df.groupby(target, dropna=False, sort=False)
    ]
    return pd.concat(parts).sort_index()
