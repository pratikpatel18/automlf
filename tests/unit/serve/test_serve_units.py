"""Model-server building blocks that need no database or MLflow (TESTING.md E2E 5 has the rest)."""

import math
import uuid
from types import SimpleNamespace

import pandas as pd
import pytest

from automl_forge.common.config import Settings
from automl_forge.common.errors import ValidationFailed
from automl_forge.serve.app import check_types, json_safe
from automl_forge.serve.drift import make_report, split_columns
from automl_forge.serve.loader import Loaded, ModelCache, predict_module
from automl_forge.services.deployment_service import (
    hash_key,
    internal_key,
    model_uri,
    new_api_key,
)

SCHEMA = {
    "cleaning": {"numeric_text_columns": ["age"], "missing_tokens": []},
    "raw_columns": [
        {"name": "income", "type": "numeric"},
        {"name": "age", "type": "categorical"},  # numbers typed as text in the file
        {"name": "city", "type": "categorical"},
        {"name": "signup", "type": "datetime"},
    ],
}


def test_api_keys_have_the_documented_shape_and_only_the_hash_is_derivable():  # S-AZ-4
    raw, digest, prefix = new_api_key()
    assert raw.startswith("amf_") and len(raw) >= 46 and prefix == raw[:12]
    assert digest == hash_key(raw) and len(digest) == 64 and raw not in digest
    assert len({new_api_key()[0] for _ in range(50)}) == 50  # random, not a counter


def test_internal_key_depends_on_the_secret_and_is_not_the_secret():
    a = internal_key(Settings(_env_file=None, secret_key="a" * 50))
    b = internal_key(Settings(_env_file=None, secret_key="b" * 50))
    assert a != b and len(a) == 64 and "a" * 50 not in a


def test_model_uri_follows_the_registry_naming():
    jid = uuid.uuid4()
    assert model_uri(jid) == f"models:/job-{jid}-best@champion"


def test_numbers_must_be_numbers_but_unknown_columns_and_nulls_pass():
    check_types([{"income": 3.5, "age": "41", "city": "Oslo", "other": {"x": 1}, "signup": None}], SCHEMA)  # fmt: skip
    check_types([{"income": None}, {"city": 7}, {}], SCHEMA)


@pytest.mark.parametrize("row", [{"income": "lots"}, {"income": True}, {"city": [1]}, {"city": {"a": 1}}])  # fmt: skip
def test_wrong_types_are_422_and_name_the_row_and_column(row):
    with pytest.raises(ValidationFailed) as e:
        check_types([{"income": 1}, row], SCHEMA)
    assert e.value.errors[0]["row"] == 1 and e.value.errors[0]["field"] in ("income", "city")


def test_at_most_twenty_type_errors_are_reported():
    with pytest.raises(ValidationFailed) as e:
        check_types([{"income": "x"}] * 100, SCHEMA)
    assert len(e.value.errors) == 20


def test_json_safe_turns_nan_and_infinity_into_null():
    out = json_safe({"a": math.nan, "b": [math.inf, 1.5, {"c": -math.inf}], 1: "x"})
    assert out == {"a": None, "b": [None, 1.5, {"c": None}], "1": "x"}


def test_split_columns_leaves_dates_out_and_treats_numeric_text_as_numbers():
    assert split_columns(SCHEMA) == (["income", "age"], ["city"])


def test_drift_ignores_columns_missing_from_the_logs_and_mixed_types():
    ref = pd.DataFrame({"income": range(100), "city": ["a", "b"] * 50, "age": [str(i) for i in range(100)]})  # fmt: skip
    cur = pd.DataFrame(
        {"income": [float(i) for i in range(0, 90, 3)], "city": ["a", None, "b"] * 10}
    )
    summary, html = make_report(ref, cur, SCHEMA)  # `age` is not in the logs at all
    assert set(summary["columns"]) == {"income", "city"} and summary["n_current"] == 30
    assert summary["dataset_drift"] is False and "<html" in html[:500].lower()


def test_a_numeric_category_with_a_gap_in_the_logs_is_not_drift():
    schema = {**SCHEMA, "raw_columns": [{"name": "grade", "type": "categorical"}]}
    ref = pd.DataFrame({"grade": [1, 2] * 50})
    cur = pd.DataFrame({"grade": [1, 2, None] * 20})  # the gap turns 1 into 1.0
    assert make_report(ref, cur, schema)[0]["drifted_columns"] == []


def test_predict_module_is_the_exported_predict_py():
    mod = predict_module()
    assert predict_module() is mod and callable(mod.predict_frame) and callable(mod.prepare)


def test_the_cache_keeps_the_most_recent_models_and_loads_each_once(monkeypatch):
    cache = ModelCache(Settings(_env_file=None, serve_cache_size=2), storage=None)  # type: ignore[arg-type]
    loads = []
    monkeypatch.setattr(cache, "_load", lambda dep, s: (loads.append(dep.id), Loaded("m", {}, dep.id))[1])  # fmt: skip
    a, b, c = (SimpleNamespace(id=x) for x in "abc")
    cache.get(a, None), cache.get(b, None), cache.get(a, None)  # type: ignore[arg-type]
    assert loads == ["a", "b"]  # `a` was a hit
    cache.get(c, None)  # type: ignore[arg-type]  # evicts the least recently used: b
    cache.get(a, None)  # type: ignore[arg-type]
    cache.get(b, None)  # type: ignore[arg-type]
    assert loads == ["a", "b", "c", "b"]
    cache.evict("a")
    cache.get(a, None)  # type: ignore[arg-type]
    assert loads[-1] == "a"
