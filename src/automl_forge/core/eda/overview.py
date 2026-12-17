"""EDA part 1: dataset overview (no plots; it is a table of facts)."""

from typing import Any


def overview(report: dict[str, Any]) -> dict[str, Any]:
    d = report["dataset"]
    return {
        "n_rows": report["n_rows"],
        "n_cols": report["n_cols"],
        "dtypes": {c["name"]: c["dtype"] for c in report["columns"]},
        "memory_mb": d["memory_mb"],
        "duplicate_rows": d["duplicate_rows"],
        "missing_pct": d["missing_pct"],
        "type_counts": d["type_counts"],
    }
