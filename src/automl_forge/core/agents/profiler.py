"""Light profile computed at upload. Type inference and full EDA come in Phases 5-6."""

import pandas as pd


def light_profile(
    df: pd.DataFrame, sample_rows: int = 100_000, seed: int = 0
) -> tuple[list[dict[str, object]], dict[str, object]]:
    """Returns (schema for `datasets.schema`, summary for `datasets.profile_summary`).

    Missing counts use all rows; unique counts use a sample of at most `sample_rows`.
    """
    sample = df if len(df) <= sample_rows else df.sample(sample_rows, random_state=seed)
    n = len(df)
    schema: list[dict[str, object]] = []
    columns: list[dict[str, object]] = []
    for c in df.columns:
        dtype, missing, unique = str(df[c].dtype), int(df[c].isna().sum()), int(sample[c].nunique())
        schema.append({"name": c, "dtype": dtype, "n_missing": missing, "n_unique": unique})
        columns.append(
            {
                "name": c,
                "dtype": dtype,
                "missing_pct": round(missing / n, 6) if n else 0.0,
                "n_unique": unique,
            }
        )
    return schema, {"n_rows": n, "sampled_rows": len(sample), "columns": columns}
