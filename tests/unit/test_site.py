"""The landing page shows real log lines and scores. These tests fail when the app moves on."""

import re
from html import unescape
from itertools import zip_longest
from pathlib import Path
from uuid import uuid4

import pandas as pd
import pytest

from automl_forge.core import registry
from automl_forge.core.agents.cleaner import clean
from automl_forge.core.agents.ingestion import ingest
from automl_forge.core.agents.preprocessor import preprocess
from automl_forge.core.agents.splitter import apply_split, split
from automl_forge.core.job_config import JobConfig, preset_algorithms

ROOT = Path(__file__).resolve().parents[2]
PAGE = (ROOT / "site" / "index.html").read_text(encoding="utf-8")
LOG_ROW = re.compile(
    r'<tr(?: data-if="(.*?)")?( hidden)?><td class="stage">(.*?)</td><td class="action">(.*?)</td>'
    r'<td>(.*?)</td><td>(?:<b class="user">)?(\w+)(?:</b>)?</td><td class="why">(.*?)</td></tr>'
)


def app_log(plan):
    """Every line the app logs for the telco data before training, with these choices."""
    overrides = {column: dict([pick.split(":")]) for column, pick in plan.items() if pick}
    cfg = JobConfig(dataset_id=uuid4(), target="Churn", column_overrides=overrides)
    df, log = ingest(pd.read_csv(ROOT / "sample_data" / "telco_churn.csv"), target="Churn")
    cleaned = clean(df, "Churn", cfg.cleaning, cfg.column_overrides)
    parts = split(cleaned.df, "Churn", "binary")
    X, _, y, _ = apply_split(cleaned.df, "Churn", parts)
    plugins = [registry.get(key) for key in preset_algorithms(cfg.preset, "binary")]
    prep = preprocess(
        X, y, cleaned.column_types, "binary", cfg.preprocessing, cfg.column_overrides, plugins
    )
    log = [*log, *cleaned.audit, *parts.audit, *prep.audit]
    return [(a.stage, a.action, a.column or "", a.decided_by, a.reason) for a in log]


def shows(rule, plan):
    """The same test as `sync()` in the page's script."""
    pairs = [pair.split("=") for pair in rule.split()]
    return all(plan[column] in allowed.split("|") for column, allowed in pairs)


def test_log_lines_are_what_the_app_writes():
    selects = re.findall(r'<select name="(\w+)".*?>(.*?)</select>', PAGE, re.S)
    options = {name: re.findall(r'<option value="(.*?)"', body) for name, body in selects}
    opening = {n: "".join(re.findall(r'value="(\S*)" selected', body)) for n, body in selects}
    plans = [
        dict(zip(options, p, strict=True)) for p in zip_longest(*options.values(), fillvalue="")
    ]
    keep = {"customerID": "type:categorical", "SeniorCitizen": "type:categorical"}
    plans += [opening, opening | keep]
    rows = [(rule, hidden, *map(unescape, row)) for rule, hidden, *row in LOG_ROW.findall(PAGE)]
    unseen = set(rows)
    for plan in plans:
        shown = [row for row in rows if shows(row[0], plan)]
        lines, real = [row[2:] for row in shown], app_log(plan)
        rest = iter(real)
        assert all(line in rest for line in lines)  # same words, in the same order
        assert all(line in lines for line in real if line[3] == "user")  # no choice is left out
        unseen -= set(shown)
    assert not unseen
    assert [r for r in rows if not r[1]] == [r for r in rows if shows(r[0], opening)]  # without JS


def test_benchmarks_match_the_docs():
    docs = (ROOT / "docs" / "BENCHMARKS.md").read_text(encoding="utf-8")
    line = r"^\| (\w+) \| \w+ \| [^|]+ \| ([\d.]+) \| ([\d.]+) \| (\w+) \| \w+ \| (\d+) \|$"
    results = re.findall(line, docs, re.M)
    assert len(results) == 5
    for name, score, baseline, best, seconds in results:
        title = name.replace("_", " ").title()
        cells = re.search(rf'<th scope="row">{title}<br>.*?</tr>', PAGE).group()
        winner, shown_baseline, shown_score, time = re.findall(r"<td.*?>(.*?)</td>", cells)
        assert winner == registry.get(best).display_name
        assert time == f"{int(seconds) // 60} min {int(seconds) % 60} s"
        for shown, real in ((shown_score, float(score)), (shown_baseline, float(baseline))):
            tolerance = 0.5 if real > 1 else 0.0005  # dollars, or 3 decimals
            assert float(shown.replace(",", "")) == pytest.approx(real, abs=tolerance)
