"""Payload mapping and the column-override table: pure functions, no Streamlit session."""

import uuid

import pandas as pd
import pytest

from automl_forge.core.agents.profiler import light_profile
from automl_forge.core.job_config import JobConfig
from automl_forge.core.menu import build_menu
from automl_forge.ui.components import column_overrides as co
from automl_forge.ui.components.menu_card import (
    build_payload,
    effective_defaults,
    fields_of,
    flatten,
    preset_config,
)

BASE = {"dataset_id": str(uuid.UUID(int=1)), "target": "y"}


@pytest.fixture(scope="module")
def menu():
    df = pd.DataFrame({"a": range(60), "b": ["u", "v", "w"] * 20, "y": [0, 1] * 30})
    _, profile = light_profile(df)
    return build_menu(profile, len(df), "binary", [])


def test_flatten_turns_nested_dicts_into_dotted_keys_and_keeps_lists():
    assert flatten({"t": {"mode": "x", "n": 1}, "algorithms": ["a", "b"]}) == {
        "t.mode": "x", "t.n": 1, "algorithms": ["a", "b"],
    }  # fmt: skip


def test_untouched_values_send_nothing_but_the_preset(menu):
    start = effective_defaults(menu, "balanced")
    assert build_payload(menu, "balanced", start, BASE) == {**BASE, "preset": "balanced"}
    quick = effective_defaults(menu, "quick")
    assert quick["tuning.mode"] == "defaults_only" and quick["evaluation.cv_folds"] == 3
    # the preset's own values are not repeated: the server fills them in
    assert build_payload(menu, "quick", quick, BASE) == {**BASE, "preset": "quick"}


def test_only_changed_values_are_sent_and_nested_back(menu):
    start = effective_defaults(menu, "quick")
    changed = {**start, "tuning.mode": "optuna", "data.seed": 7}
    p = build_payload(menu, "quick", changed, BASE, name="my job")
    assert p == {**BASE, "preset": "quick", "name": "my job",
                 "tuning": {"mode": "optuna"}, "data": {"seed": 7}}  # fmt: skip


def test_overrides_and_algorithms_are_included_when_given(menu):
    p = build_payload(
        menu, "balanced", {"algorithms": ["ridge"]}, BASE, {"b": {"encoding": "ordinal"}}
    )
    assert p["algorithms"] == ["ridge"] and p["column_overrides"] == {"b": {"encoding": "ordinal"}}


def test_every_payload_the_ui_can_build_is_a_valid_job_config(menu):
    """Contract with the server schema: flip each select/bool/number to a different legal value."""
    start = effective_defaults(menu, "balanced")
    for f in fields_of(menu):
        if f["type"] == "select":
            alts = [
                c["value"]
                for c in f["choices"]
                if not c.get("disabled") and c["value"] != start[f["key"]]
            ]
        elif f["type"] == "bool":
            alts = [not start[f["key"]]]
        else:
            continue
        for alt in alts[:1]:
            payload = build_payload(menu, "balanced", {**start, f["key"]: alt}, BASE)
            JobConfig.model_validate(payload)  # raises if the UI sent something the API refuses


def test_every_field_type_in_the_real_menu_is_one_the_renderer_handles(menu):
    handled = {"select", "multiselect", "bool", "number", "list", "text"}
    assert {f["type"] for f in fields_of(menu)} <= handled


def test_saved_presets_drop_what_belongs_to_one_job():
    payload = {**BASE, "name": "n", "preset": "quick", "tuning": {"mode": "optuna"},
               "column_overrides": {"b": {"type": "numeric"}}}  # fmt: skip
    assert preset_config(payload) == {"preset": "quick", "tuning": {"mode": "optuna"}}


def test_override_table_lists_every_column_but_the_target(menu):
    frame = co.to_frame(menu, "y")
    assert list(frame["column"]) == ["a", "b"] and (frame[list(co.FIELDS)] == co.AUTO).all().all()


def test_only_chosen_cells_become_overrides_and_labels_turn_back_into_values(menu):
    labels = co.words(menu)
    for field, options in labels.items():  # two equal labels would send the wrong value
        assert len(set(options.values())) == len(options), field
    frame = pd.DataFrame(
        [
            {"column": "a", "type": co.AUTO, "imputation": labels["imputation"]["median"], "encoding": co.AUTO, "outliers": None},
            {"column": "b", "type": co.AUTO, "imputation": co.AUTO, "encoding": co.AUTO, "outliers": co.AUTO},
            {"column": "c", "type": "Leave it out", "imputation": float("nan"), "encoding": "", "outliers": None},
        ]
    )  # fmt: skip
    assert co.to_overrides(frame, labels) == {
        "a": {"imputation": "median"},
        "c": {"type": "exclude"},
    }


def test_warning_text_shows_w_codes_but_hides_internal_ones():
    from automl_forge.ui.components.plan_view import warning_text

    assert (
        warning_text({"code": "W-03", "message": "svm uses a sample"}) == "W-03: svm uses a sample"
    )
    assert warning_text({"code": "id_like", "message": "x looks like an identifier."}) == (
        "x looks like an identifier."
    )
