import numpy as np
import pytest

from automl_forge.core.agents import reporter
from automl_forge.core.agents.evaluator import evaluate
from automl_forge.core.agents.explainer import ExplainResult
from automl_forge.core.agents.reporter import ReportInput, generate_report, render_html
from automl_forge.core.agents.trainer import ModelResult
from automl_forge.core.context import AuditEntry

EVIL = "<script>alert(1)</script>"
SECTIONS = ["summary", "menu-card", "data-profile", "cleaning", "leaderboard", "evaluation",
            "explainability", "warnings", "reproducibility"]  # fmt: skip
Y = np.array(["a", "b"] * 50)


def result(key="logistic_regression", cv=0.85, test=0.8):
    return ModelResult(key, "succeeded", cv_mean=cv, cv_std=0.01, latency_ms_per_1000=5.0,
                       test_metrics={"roc_auc": test, "f1": 0.5}, n_trials=1)  # fmt: skip


def make(results=None, **kw):
    ev = evaluate(results if results is not None else [result()], Y, Y, "binary", "roc_auc")
    plan = {"columns": {EVIL: {"name": EVIL, "type": "numeric", "imputation": {"value": "mean", "by": "user"}}},  # fmt: skip
            "pipelines": {"logistic_regression": {"scaling": {"value": "standard", "by": "auto"}}}}  # fmt: skip
    base = dict(
        title=EVIL, target="y", task_type="binary", metric="roc_auc",
        config={"seed": 1, "tuning": {"mode": "optuna"}, "algorithms": ["knn", "ridge"]},
        profile={"n_rows": 100, "n_cols": 3, "dataset": {"duplicate_rows": 0, "missing_pct": 0.0},
                 "columns": [{"name": EVIL, "inferred_type": "numeric", "missing_pct": 0.0, "n_unique": 5}]},
        plan=plan, audit=[AuditEntry("clean", "drop", EVIL, "auto", f"because {EVIL}")],
        evaluation=ev, explain=ExplainResult("skipped", "explainability is disabled"),
        split={"n_train": 80, "n_test": 20}, seed=1, warnings=[{"code": "W-01", "message": "heads up"}],
    )  # fmt: skip
    return ReportInput(**{**base, **kw})


def test_html_has_every_section_and_the_menu_card_choices():
    html = render_html(make())
    for s in SECTIONS:
        assert f'id="{s}"' in html
    assert "tuning.mode" in html and "optuna" in html and "knn, ridge" in html  # Menu Card values
    assert "mean (you)" in html  # a user decision is marked as such
    assert "W-01" in html and "Not run: explainability is disabled" in html


def test_untrusted_names_are_escaped_everywhere():
    html = render_html(make())
    assert EVIL not in html and html.count("&lt;script&gt;alert(1)&lt;/script&gt;") >= 4


def test_a_run_without_models_still_renders():
    html = render_html(make(results=[]))
    assert "No model trained successfully" in html
    assert 'id="reproducibility"' in html


def test_formats_are_honoured_and_the_model_card_is_always_written(tmp_path):
    res = generate_report(make(), ["html"], tmp_path)
    assert sorted(p.name for p in res.files) == ["model_card.md", "report.html"]
    assert not (tmp_path / "report.pdf").exists() and not res.warnings


def test_a_missing_pdf_engine_is_reported_not_raised(tmp_path, monkeypatch):
    monkeypatch.setattr(reporter, "_write_pdf", lambda html, path: "OSError: no GTK")
    res = generate_report(make(), ["html", "pdf"], tmp_path)
    assert (tmp_path / "report.html").exists() and not (tmp_path / "report.pdf").exists()
    assert "no GTK" in res.warnings[0]
    assert (res.audit[0].action, res.audit[0].decided_by) == ("pdf_unavailable", "system")


def test_pdf_only_still_builds_from_the_html(tmp_path, monkeypatch):
    monkeypatch.setattr(
        reporter, "_write_pdf", lambda html, path: path.write_bytes(b"%PDF") and None
    )
    res = generate_report(make(), ["pdf"], tmp_path)
    assert (tmp_path / "report.pdf") in res.files and not (tmp_path / "report.html").exists()


def test_a_real_pdf_when_weasyprint_is_available(tmp_path):
    if reporter._write_pdf("<p>x</p>", tmp_path / "probe.pdf") is not None:
        pytest.skip("WeasyPrint needs the GTK3 runtime (see TODO.md Phase 16)")
    res = generate_report(make(), ["pdf"], tmp_path)
    assert (tmp_path / "report.pdf").read_bytes()[:4] == b"%PDF"
    assert not res.warnings


def test_model_card_content_and_the_knn_privacy_note(tmp_path):
    card = reporter.render_model_card(make())
    for s in ("## Intended use", "## Data", "## Metrics", "## Limitations", "## Privacy"):
        assert s in card
    assert "0.8000" in card and "heads up" in card and "stores the training rows" not in card
    knn = reporter.render_model_card(make(results=[result("knn")]))
    assert "stores the training rows" in knn and "contains training rows" in knn


def test_any_pdf_engine_failure_is_a_warning_not_a_crash(tmp_path, monkeypatch):
    """WeasyPrint 62 with pydyf >= 0.11 raises AttributeError, not OSError: seen in the worker."""
    import sys
    import types

    class Broken:
        def __init__(self, string):
            pass

        def write_pdf(self, path):
            raise AttributeError("'super' object has no attribute 'transform'")

    monkeypatch.setitem(sys.modules, "weasyprint", types.SimpleNamespace(HTML=Broken))
    res = generate_report(make(), ["html", "pdf"], tmp_path)
    assert (tmp_path / "report.html").exists() and not (tmp_path / "report.pdf").exists()
    assert "AttributeError" in res.warnings[0] and res.audit[0].action == "pdf_unavailable"


def test_a_warning_passed_in_and_by_the_evaluator_is_listed_once():
    ev = evaluate([result(cv=0.95, test=0.80)], Y, Y, "binary", "roc_auc")
    assert ev.warnings  # the overfit gap
    html = render_html(make(warnings=list(ev.warnings)))
    assert html.count("overfit_gap") == 1
