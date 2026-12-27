"""EDA part 8: deterministic, rule-based findings. Each insight names its statistic."""

from typing import Any

import pandas as pd
from scipy.stats import chi2_contingency, mannwhitneyu

MAX_PER_RULE = 10
MIN_GROUP = 30  # rows needed in both the missing and the present group for the missingness test
THRESHOLD = {"cramers_v": 0.3, "spearman_rho": 0.3, "eta2": 0.1}
LABEL = {"cramers_v": "Cramér's V", "spearman_rho": "Spearman ρ", "eta2": "η²"}


def _ins(
    rule: str, columns: list[str], stat: str, value: float, message: str, hint: str | None = None
) -> dict[str, Any]:
    return {
        "rule": rule,
        "columns": columns,
        "statistic": {"name": stat, "value": round(float(value), 4)},
        "message": message,
        "hint": hint,
    }


def _missing_flag_p(flag: pd.Series, y: pd.Series, task: str) -> float:
    if task == "regression":
        return float(mannwhitneyu(y[flag], y[~flag]).pvalue)
    return float(chi2_contingency(pd.crosstab(flag, y), correction=False)[1])


def insights(
    report: dict[str, Any],
    target: str | None,
    info: dict[str, Any] | None,
    bivariate_stats: list[dict[str, Any]],
    high_pairs: list[dict[str, Any]],
    flags: pd.DataFrame | None = None,
    y: pd.Series | None = None,
) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    strong = [r for r in bivariate_stats if abs(r["effect"]) >= THRESHOLD[r["effect_name"]]]
    for r in strong[:MAX_PER_RULE]:
        label, value = LABEL[r["effect_name"]], abs(r["effect"])
        msg = f"`{r['column']}` is strongly associated with `{target}` ({label} {value:.2f})"
        out.append(_ins("strong_association", [r["column"]], r["effect_name"], r["effect"], msg))
    if flags is not None and y is not None and info is not None:
        for name in flags.columns:
            f = flags[name]
            if f.sum() < MIN_GROUP or (~f).sum() < MIN_GROUP:
                continue
            p = _missing_flag_p(f, y, info["task_type"])
            if p < 0.01:
                msg = f"Whether `{name}` is missing is related to `{target}` (p = {p:.1e})"
                hint = "Keep the missing-value indicator (missing_indicators)."
                out.append(_ins("informative_missingness", [name], "p_value", p, msg, hint))
    for r in high_pairs[:MAX_PER_RULE]:
        label = LABEL.get(r["method"], r["method"].capitalize())
        msg = f"`{r['a']}` and `{r['b']}` are almost redundant ({label} {r['value']:.2f})"
        out.append(_ins("multicollinearity", [r["a"], r["b"]], r["method"], r["value"], msg))
    for c in report["columns"]:
        if c["name"] == target:
            continue
        stats = c.get("stats") or {}
        if c["inferred_type"] == "numeric" and abs(stats.get("skew", 0.0)) > 1:
            msg = f"`{c['name']}` is skewed (skew {stats['skew']:.2f})"
            hint = "Try the yeo_johnson skew transform."
            out.append(_ins("skewed_feature", [c["name"]], "skew", stats["skew"], msg, hint))
        if c["inferred_type"] == "categorical" and c["n_unique"] > 50:
            msg = f"`{c['name']}` has {c['n_unique']} levels"
            out.append(
                _ins(
                    "high_cardinality",
                    [c["name"]],
                    "n_levels",
                    c["n_unique"],
                    msg,
                    "Consider target encoding.",
                )
            )
    if info and info["imbalance_ratio"] is not None and info["imbalance_ratio"] < 0.2:
        ratio = info["imbalance_ratio"]
        msg = f"Classes are imbalanced (smallest/largest {ratio:.2f})"
        out.append(
            _ins(
                "imbalance",
                [target or ""],
                "imbalance_ratio",
                ratio,
                msg,
                "See the imbalance option.",
            )
        )
    return out
