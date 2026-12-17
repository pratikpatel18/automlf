import json
import re
import sys
import textwrap
from pathlib import Path

import numpy as np
import optuna
import pytest

from automl_forge.core import registry
from automl_forge.core.registry import base

optuna.logging.set_verbosity(optuna.logging.WARNING)
DOCS = Path(__file__).resolve().parents[3] / "docs" / "MENU_CARD.md"
TASKS = {"B": "binary", "M": "multiclass", "R": "regression"}
PLUGINS = registry.all_plugins()
CASES = [(p.key, str(t)) for p in PLUGINS for t in sorted(p.task_types)]


def menu_card_rows():
    """Rows of the algorithm table in MENU_CARD.md §8 (the single source of truth)."""
    text = DOCS.read_text(encoding="utf-8")
    section = text.split("## 8. Section E")[1].split("## 9.")[0]
    rows = {}
    for line in section.splitlines():
        cells = [c.strip().strip("`") for c in line.strip().strip("|").split("|")]
        if len(cells) >= 8 and re.fullmatch(r"[a-z_]+", cells[0]) and cells[0] != "key":
            rows[cells[0]] = cells
    return rows


def data(task, n=200, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 6))
    signal = X[:, 0] + 0.5 * X[:, 1]
    if task == "regression":
        return X, signal + rng.normal(0, 0.1, n)
    if task == "multiclass":
        return X, np.digitize(signal, [-0.5, 0.5])
    return X, (signal > 0).astype(int)


def test_discovery_finds_all_fourteen_plugins_with_unique_keys():
    keys = [p.key for p in registry.all_plugins()]
    assert len(keys) == len(set(keys)) == 14


def test_properties_match_menu_card_section_8():
    rows = menu_card_rows()
    assert set(rows) == {p.key for p in PLUGINS}
    for p in PLUGINS:
        _, name, tasks, speed, interp, scaling, weight, explainer, *_ = rows[p.key]
        assert p.display_name == name, p.key
        assert {str(t) for t in p.task_types} == {TASKS[c.strip()] for c in tasks.split(",")}, p.key
        assert (p.speed, p.interpretability) == (speed, interp), p.key
        assert p.needs_scaling == (scaling == "yes"), p.key
        assert p.supports_class_weight == (weight == "yes"), p.key
        assert str(p.explainer) == explainer, p.key
    assert registry.get("svm").max_train_rows == registry.get("knn").max_train_rows == 20_000
    assert all(p.max_train_rows is None for p in PLUGINS if p.key not in ("svm", "knn"))


@pytest.mark.parametrize(("key", "task"), CASES)
def test_plugin_contract(key, task):
    plugin = registry.get(key)
    X, y = data(task)
    defaults = plugin.default_params(task)
    json.dumps(defaults)  # stored with the run, so it must be plain JSON
    model = plugin.build(task, defaults, 0).fit(X, y)
    pred = model.predict(X)
    assert len(pred) == 200 and np.isfinite(np.asarray(pred, dtype=float)).all()
    if task != "regression":
        assert plugin.supports_class_weight == ("class_weight" in model.get_params()), key
        scores = registry.get(key)  # noqa: F841
    again = plugin.build(task, defaults, 0).fit(X, y).predict(X)
    assert (np.asarray(pred) == np.asarray(again)).all()  # same seed, same model


@pytest.mark.parametrize(("key", "task"), CASES)
def test_search_space_samples_build_and_fit(key, task):
    plugin = registry.get(key)
    X, y = data(task, n=120)
    study = optuna.create_study(sampler=optuna.samplers.RandomSampler(seed=1))
    for _ in range(3):
        trial = study.ask()
        sampled = plugin.search_space(trial, task)
        assert sampled and all(k in trial.params for k in sampled)
        json.dumps(sampled)
        params = {**plugin.default_params(task), **sampled}
        plugin.build(task, params, 0).fit(X, y)
        study.tell(trial, 0.0)


@pytest.mark.parametrize("plugin", PLUGINS, ids=lambda p: p.key)
def test_declared_properties_are_well_formed(plugin):
    assert plugin.task_types and plugin.description and plugin.display_name
    assert plugin.max_train_rows is None or plugin.max_train_rows > 0
    assert isinstance(plugin.explainer, registry.ExplainerKind)


def test_for_task_filters():
    reg = {p.key for p in registry.for_task("regression")}
    assert {"ridge", "elastic_net", "random_forest"} <= reg and "logistic_regression" not in reg
    assert "naive_bayes" not in reg
    clf = {p.key for p in registry.for_task("binary")}
    assert "logistic_regression" in clf and "ridge" not in clf


def test_recommended_sets_exist_and_are_task_specific():
    keys = {p.key for p in PLUGINS}
    assert all(k in keys for ks in registry.RECOMMENDED.values() for k in ks)
    assert registry.is_recommended("logistic_regression", "binary")
    assert not registry.is_recommended("logistic_regression", "regression")
    assert registry.is_recommended("ridge", "regression")
    assert registry.is_recommended("xgboost")


def test_unknown_key_and_duplicate_and_incomplete_plugins():
    with pytest.raises(KeyError, match="Unknown"):
        registry.get("catboost")
    with pytest.raises(ValueError, match="Duplicate"):
        base.register(type(registry.get("ridge")))
    with pytest.raises(TypeError, match="missing"):

        @base.register
        class Broken(base.AlgorithmPlugin):  # no properties declared
            def build(self, task, params, seed): ...
            def default_params(self, task): ...
            def search_space(self, trial, task): ...


def test_a_new_plugin_package_registers_automatically(tmp_path, monkeypatch):
    pkg = tmp_path / "temp_plugins"
    pkg.mkdir()
    (pkg / "__init__.py").write_text("")
    (pkg / "dummy.py").write_text(
        textwrap.dedent(
            """
            from sklearn.dummy import DummyClassifier
            from automl_forge.core.registry.base import AlgorithmPlugin, ExplainerKind, TaskType, register

            @register
            class DummyPlugin(AlgorithmPlugin):
                key = "temp_dummy"
                display_name = "Dummy"
                description = "test"
                task_types = {TaskType.BINARY}
                speed = "very fast"
                interpretability = "high"
                needs_scaling = False
                supports_class_weight = False
                max_train_rows = None
                explainer = ExplainerKind.KERNEL
                def build(self, task, params, seed): return DummyClassifier(**params)
                def default_params(self, task): return {"strategy": "prior"}
                def search_space(self, trial, task): return {}
            """
        )
    )
    monkeypatch.syspath_prepend(str(tmp_path))
    try:
        registry.discover("temp_plugins")
        assert registry.get("temp_dummy").display_name == "Dummy"
        assert "temp_dummy" in {p.key for p in registry.for_task("binary")}
    finally:
        base._PLUGINS.pop("temp_dummy", None)
        sys.modules.pop("temp_plugins.dummy", None)
