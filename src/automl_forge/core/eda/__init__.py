"""EDA (AGENTS.md §3, parts 1-3 and 7). Parts 4-6 and 8 arrive in Phase 6.

Everything works on in-memory copies; the input frame is never modified.
"""

from typing import Any

import pandas as pd

from automl_forge.core.eda.correlations import correlations
from automl_forge.core.eda.missingness import missingness
from automl_forge.core.eda.overview import overview
from automl_forge.core.eda.univariate import univariate


def run_eda(
    df: pd.DataFrame,
    report: dict[str, Any],
    *,
    max_columns: int = 30,
    plot_sample_rows: int = 5000,
    seed: int = 0,
) -> dict[str, Any]:
    """`report` is the output of `agents.profiler.profile(df)`."""
    return {
        "overview": overview(report),
        "univariate": univariate(df, report, plot_sample_rows, seed, max_columns),
        "missing": missingness(df, report, seed, max_columns),
        "correlations": correlations(df, report, max_columns),
    }
