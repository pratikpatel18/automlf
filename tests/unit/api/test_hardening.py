"""Static guards for SECURITYCHECK S-WEB-1, S-WEB-2 and S-EX-1."""

import re
from pathlib import Path

from fastapi.routing import APIRoute

from automl_forge.api.main import app


def test_every_request_body_model_forbids_unknown_fields():  # S-WEB-2
    checked = 0
    for route in app.routes:
        if isinstance(route, APIRoute) and route.body_field is not None:
            model = route.body_field.type_
            if hasattr(model, "model_config") and not model.__name__.startswith(
                "Body_"
            ):  # form uploads
                assert model.model_config.get("extra") == "forbid", (route.path, model)
                checked += 1
    assert checked >= 8


def test_no_dynamic_code_or_unsafe_deserialisation_in_src():  # S-EX-1
    bad = re.compile(r"\b(eval|exec)\(|pickle\.loads?\(|yaml\.load\(|shell=True")
    hits = []
    for path in Path("src").rglob("*.py"):
        for n, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            if bad.search(line) and "noqa" not in line and "nosec" not in line:
                hits.append(f"{path}:{n}: {line.strip()}")
    assert hits == []


def test_sql_is_only_bound_parameters():  # S-WEB-1
    for path in Path("src").rglob("*.py"):
        text_ = path.read_text(encoding="utf-8")
        for m in re.finditer(r"\btext\(\s*f[\"']", text_):  # text(f"...") would interpolate
            raise AssertionError(f"f-string SQL in {path}: {text_[m.start() : m.start() + 60]}")


def test_export_and_report_carry_the_pickle_and_privacy_warnings():  # S-OUT-4, S-PRIV-4
    from automl_forge.core.agents.packager import README

    templates = Path("src/automl_forge/core/templates")
    assert "Loading a pickle can run any code" in README
    assert "Python pickle" in (templates / "model_card.md.j2").read_text(encoding="utf-8")
    assert "personal data" in (templates / "report.html.j2").read_text(encoding="utf-8")
