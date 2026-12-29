import hashlib
import importlib
import json
import os
import subprocess
import sys
import zipfile
from dataclasses import replace

import joblib
import numpy as np
import pandas as pd
import pytest

from automl_forge.core import registry
from automl_forge.core.agents import packager
from automl_forge.core.agents.cleaner import clean
from automl_forge.core.agents.evaluator import evaluate
from automl_forge.core.agents.packager import PackageError, PackageInput, build_package
from automl_forge.core.agents.preprocessor import preprocess
from automl_forge.core.agents.splitter import apply_split, save_split, split
from automl_forge.core.agents.trainer import train_algorithm
from automl_forge.core.loaders import read_table
from automl_forge.core.schemas import (
    CleaningOptions,
    ColumnOverride,
    OutputOptions,
    PreprocessingOptions,
)
from automl_forge.serve.loader import predict_module

TARGET = "y"


def raw_frame(n=240, seed=0):
    """Messy raw table: numeric text with placeholders, dates, a yes/no flag, a formula cell."""
    rng = np.random.default_rng(seed)
    income = rng.normal(50, 15, n).round(3)
    flag = rng.choice(["yes", "no"], n)
    age = rng.integers(18, 80, n).astype(str).astype(object)
    age[rng.random(n) < 0.08] = "N/A"
    city = rng.choice(["north", "south", "east"], n).astype(object)
    city[0] = '=HYPERLINK("http://evil")'
    dates = pd.to_datetime("2020-01-01") + pd.to_timedelta(rng.integers(0, 1400, n), unit="D")
    y = np.where(income + 10 * (flag == "yes") + rng.normal(0, 8, n) > 55, "high", "low")
    return pd.DataFrame({"income": income, "flag": flag, "age": age, "city": city,
                         "signup": dates.strftime("%Y-%m-%d"), TARGET: y})  # fmt: skip


def make_input(tmp, task="binary", metric="roc_auc", keys=("logistic_regression", "random_forest"),
               raw=None, cleaning=None, pp=None, overrides=None):  # fmt: skip
    cleaning, overrides = cleaning or CleaningOptions(), overrides or {}
    if raw is None:
        raw = raw_frame()
        if task == "regression":
            raw[TARGET] = raw["income"] * 2 + np.random.default_rng(1).normal(0, 3, len(raw))
    res = clean(raw, TARGET, cleaning, overrides)
    sp = split(res.df, TARGET, task, seed=1, cv_folds=3)
    Xtr, Xte, ytr, yte = apply_split(res.df, TARGET, sp)
    plugins = [registry.get(k) for k in keys]
    prep = preprocess(Xtr, ytr, res.column_types, task, pp or PreprocessingOptions(), overrides,
                      plugins, cv_folds=3, seed=1)  # fmt: skip
    runs = [train_algorithm(p, prep.make_pipeline, Xtr, ytr, Xte, yte, task, metric=metric,
                            cv_folds=3, seed=1, out_dir=tmp / "models") for p in plugins]  # fmt: skip
    ev = evaluate(runs, ytr, yte, task, metric)
    inp = PackageInput(
        job_id="t1", config={"seed": 1, "target": TARGET}, output=OutputOptions(),
        task_type=task, target=TARGET, metric=metric, cleaning=cleaning.model_dump(),
        column_types=res.column_types, audit=res.audit, plan=prep.plan.to_dict(), evaluation=ev,
        results=runs, X_train=Xtr, raw_sample=raw.drop(columns=[TARGET]).head(5),
        cleaned_df=res.df,
        split_info=save_split(sp, tmp),
    )  # fmt: skip
    return inp, raw, res


@pytest.fixture(scope="module")
def base(tmp_path_factory):
    return make_input(tmp_path_factory.mktemp("pkg"))


def names(z):
    return set(zipfile.ZipFile(z).namelist())


def test_default_export_has_the_documented_layout_and_a_matching_sha256(base, tmp_path):
    inp, _, _ = base
    r = build_package(inp, tmp_path)
    got = names(r.zip_path)
    for want in ("README.txt", "config.yaml", "notebook.ipynb", "model/best_pipeline.joblib",
                 "model/feature_schema.json", "model/metrics.json", "inference/predict.py",
                 "inference/app.py", "inference/requirements.txt", "inference/Dockerfile",
                 "reports/cleaning_audit_log.json", "reports/resolved_plan.json",
                 "reports/leaderboard.csv", "data/cleaned_dataset.csv", "data/split_info.json"):  # fmt: skip
        assert want in got, want
    assert r.sha256 == hashlib.sha256(r.zip_path.read_bytes()).hexdigest()
    assert (tmp_path / f"{r.zip_path.name}.sha256").read_text().startswith(r.sha256)
    assert not any(p.name.startswith("_stage") for p in tmp_path.iterdir())  # staging is removed
    assert not any(n.startswith("model/all/") for n in got)


@pytest.mark.parametrize(
    ("opts", "present", "absent"),
    [
        (dict(include_cleaned_data=False), ["README.txt"], ["data/cleaned_dataset.csv", "data/split_info.json", "notebook.ipynb", "reports/eda_report.html"]),
        (dict(), ["data/cleaned_dataset.csv", "reports/eda_report.html"], []),
        (dict(models="all"), ["model/all/logistic_regression.joblib", "model/all/random_forest.joblib"], []),
        (dict(report_formats=["html"]), ["reports/final_report.html"], ["reports/final_report.pdf"]),
        (dict(include_eda_report=False), [], ["reports/eda_report.html"]),
    ],
)  # fmt: skip
def test_output_options_shape_the_zip(base, tmp_path, tmp_path_factory, opts, present, absent):
    inp, _, _ = base
    rd = tmp_path_factory.mktemp("rep")
    for f in ("report.html", "report.pdf", "model_card.md"):
        (rd / f).write_text("x")
    eda = rd / "eda.html"
    eda.write_text("x")
    got = names(build_package(replace(inp, output=OutputOptions(**opts), report_dir=rd,
                                      eda_report=eda), tmp_path).zip_path)  # fmt: skip
    assert set(present) <= got and not set(absent) & got


@pytest.mark.parametrize("with_data", [True, False])
def test_the_readme_says_which_data_is_in_the_zip(base, tmp_path, with_data):
    inp = replace(base[0], output=OutputOptions(include_cleaned_data=with_data))
    text = zipfile.ZipFile(build_package(inp, tmp_path).zip_path).read("README.txt").decode()
    assert ("hold rows of your data" in text) is with_data
    assert ("KNN imputation keep training rows" in text) is not with_data


def test_cleaned_csv_is_formula_escaped(base, tmp_path):
    inp, _, _ = base
    z = zipfile.ZipFile(build_package(inp, tmp_path).zip_path)
    csv = z.read("data/cleaned_dataset.csv").decode()
    assert "'=HYPERLINK" in csv and ",=HYPERLINK" not in csv


def extract_and_predict(zip_path, rows, tmp_path):
    z = tmp_path / "x"
    zipfile.ZipFile(zip_path).extractall(z)
    rows.to_csv(tmp_path / "in.csv", index=False)
    env = {"AUTOML_SELFTEST": "1", "PYTHONUTF8": "1", "PATH": ""}

    run = subprocess.run([sys.executable, "-s", str(z / "inference" / "predict.py"),
                          "--input", str(tmp_path / "in.csv"), "--output", str(tmp_path / "out.csv")],
                         cwd=tmp_path, env={**os.environ, **env}, capture_output=True, text=True)  # fmt: skip
    assert run.returncode == 0, run.stderr
    return pd.read_csv(tmp_path / "out.csv"), run.stderr


def test_predict_py_on_raw_rows_matches_the_in_process_pipeline(base, tmp_path):
    inp, raw, res = base
    r = build_package(inp, tmp_path)
    rows = raw.drop(columns=[TARGET]).iloc[:40]
    out, _ = extract_and_predict(r.zip_path, rows, tmp_path)
    best = joblib.load(
        next(x.model_path for x in inp.results if x.algorithm == inp.evaluation.best)
    )
    expected = best.predict_proba(res.df[inp.X_train.columns].iloc[:40])  # same rows, cleaned
    classes = json.loads(zipfile.ZipFile(r.zip_path).read("model/feature_schema.json"))["classes"]
    np.testing.assert_allclose(out[[f"proba_{c}" for c in classes]].to_numpy(), expected, atol=1e-9)
    assert set(out["prediction"]) <= set(classes)


def test_the_cleaned_file_of_the_zip_can_be_scored_too(base, tmp_path):
    """WALKTHROUGH.md step 6. That file holds the parts of a date instead of the date."""
    inp, _, res = base
    z = zipfile.ZipFile(build_package(inp, tmp_path).zip_path)
    rows = pd.read_csv(z.open("data/cleaned_dataset.csv"), dtype=str, keep_default_na=False)
    assert "signup" not in rows and "signup_month" in rows
    out, stderr = extract_and_predict(z.filename, rows[1:], tmp_path)  # row 0: an escaped formula
    best = joblib.load(
        next(x.model_path for x in inp.results if x.algorithm == inp.evaluation.best)
    )
    expected = best.predict_proba(res.df[inp.X_train.columns][1:])
    np.testing.assert_allclose(out[["proba_high", "proba_low"]].to_numpy(), expected, atol=1e-9)
    assert "missing" not in stderr


@pytest.fixture(scope="module")
def tricky(tmp_path_factory):
    """Columns whose meaning a new file can change: it holds fewer values, so they look different."""
    tmp, rng, n = tmp_path_factory.mktemp("tricky"), np.random.default_rng(3), 240
    when = pd.Series(pd.to_datetime("2023-01-01") + pd.to_timedelta(rng.integers(0, 700, n), "D"))
    stamp = pd.to_datetime("2024-01-01") + pd.to_timedelta(rng.integers(0, 24, n), "h")
    raw = pd.DataFrame({
        "senior": rng.integers(0, 2, n), "grade": rng.integers(1, 4, n),
        "code": rng.choice(["00501", "00777", "A12"], n), "kind": rng.choice(["None", "Brick"], n),
        "when": when.dt.strftime("%d/%m/%Y"), "stamp": stamp.strftime("%Y-%m-%dT%H:00:00+05:30"),
        " size": rng.normal(size=n).round(4),
    })  # fmt: skip
    price = (raw["senior"] * 20 + raw["grade"] * 9 + (raw["code"] == "00501") * 15 + 3 * raw[" size"]
             + (raw["kind"] == "None") * 12 + when.dt.month + stamp.hour)  # fmt: skip
    raw[TARGET] = price.round(4).astype(str)
    raw.loc[n - 1, TARGET] = "?"  # a target coerced to a number must not become an input column
    raw.to_csv(tmp / "up.csv", index=False)
    up = read_table(tmp / "up.csv", "csv", max_rows=10**6, max_cols=500)
    inp, _, res = make_input(
        tmp, "regression", "rmse", ("ridge",), raw=up,
        cleaning=CleaningOptions(datetime_parts=["month", "hour"]),
        pp=PreprocessingOptions(missing_indicators="on"),
        overrides={"senior": ColumnOverride(type="categorical", encoding="onehot")},
    )  # fmt: skip
    model = joblib.load(inp.results[0].model_path)
    expected = pd.Series(model.predict(res.df[inp.X_train.columns]))
    return build_package(inp, tmp), raw.drop(columns=[TARGET]), up, expected, model


def test_new_rows_are_read_like_the_training_rows_whatever_else_is_in_their_file(tricky, tmp_path):
    pkg, raw, up, expected, model = tricky
    # only digit codes, one kind, and a first date that alone would read as month/day
    ambiguous = raw["when"].str[:2].astype(int) <= 12
    some = raw[(raw["code"] != "A12") & (raw["kind"] == "None") & ambiguous].index
    out, stderr = extract_and_predict(pkg.zip_path, raw.loc[some], tmp_path)
    np.testing.assert_allclose(out["prediction"], expected[some])
    assert stderr == ""

    # as the upload allows: another separator, an older Excel's encoding, more columns than needed
    more = {"when_month": 99, "a, b, c, d, e, f, g, h, i, é": "é"}
    (tmp_path / "semi").mkdir()
    raw.loc[some].assign(**more).to_csv(
        tmp_path / "semi" / "new.csv", index=False, sep=";", encoding="cp1252"
    )
    schema = json.loads(zipfile.ZipFile(pkg.zip_path).read("model/feature_schema.json"))
    rows = predict_module().read(tmp_path / "semi" / "new.csv", schema)
    np.testing.assert_allclose(
        predict_module().predict_frame(rows, model, schema)[0]["prediction"], expected[some]
    )
    body = json.loads(up.loc[some].to_json(orient="records"))  # what a client of the server sends
    served, notes = predict_module().predict_frame(pd.DataFrame(body), model, schema)
    np.testing.assert_allclose(served["prediction"], expected[some])
    assert notes == []


def test_a_first_gap_or_a_stray_word_in_a_new_file_only_touches_its_own_row(tricky, tmp_path):
    pkg, raw, _, expected, _ = tricky
    rows = raw.head(30).astype({"grade": object, " size": object})
    rows.loc[0, " size"] = np.nan  # no gap in training: the missing-value flags met a new one
    rows.loc[1, " size"], rows.loc[1, "when"], rows.loc[2, "grade"] = "big", "soon", "?"
    out, stderr = extract_and_predict(pkg.zip_path, rows, tmp_path)
    np.testing.assert_allclose(out["prediction"][3:], expected[3:30])
    assert out["prediction"].notna().all()
    assert "column 'size': 1 values are not numbers" in stderr
    assert "column 'when': 1 values are not dates" in stderr


@pytest.mark.parametrize("task", ["binary", "regression"])
def test_every_notebook_cell_runs_and_repeats_the_reported_score(tmp_path, task):
    metric = "accuracy" if task == "binary" else "rmse"
    if task == "binary":  # with a category called None and one called 0 or 1
        rng = np.random.default_rng(2)
        kind, flag = rng.choice(["None", "Brick"], 240), rng.integers(0, 2, 240)
        y = np.where((kind == "None") ^ (rng.random(240) < 0.1), "low", "high")
        raw = pd.DataFrame({"kind": kind, "flag": flag, "x": rng.normal(size=240), TARGET: y})
        as_category = {"flag": ColumnOverride(type="categorical")}
        inp = make_input(tmp_path, task, metric, ("random_forest",), raw, overrides=as_category)[0]
    else:
        inp = make_input(tmp_path, task, metric, ("ridge",))[0]
    z = tmp_path / "x"
    zipfile.ZipFile(build_package(inp, tmp_path).zip_path).extractall(z)
    nb = json.loads((z / "notebook.ipynb").read_text(encoding="utf-8"))
    code = [  # Jupyter is not a dependency: stand in for the two names the notebook imports
        "import sys, types",
        "sys.modules['IPython'] = types.ModuleType('IPython')",
        "ip = sys.modules['IPython.display'] = types.ModuleType('IPython.display')",
        "ip.Image, ip.display = dict, print",
        *("".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"),
        f"print('SCORES', *results.loc['{metric}'])",
    ]
    run = subprocess.run(
        [sys.executable, "-c", "\n".join(code)], cwd=z, capture_output=True, text=True
    )
    assert run.returncode == 0, run.stderr
    saved, retrained = map(float, run.stdout.split("SCORES")[1].split())
    best = next(r for r in inp.results if r.algorithm == inp.evaluation.best)
    assert saved == pytest.approx(best.test_metrics[metric])
    assert retrained == pytest.approx(saved, rel=0.05)


def test_missing_columns_become_nan_with_a_warning_and_extras_are_ignored(base, tmp_path):
    inp, raw, _ = base
    r = build_package(inp, tmp_path)
    rows = raw.drop(columns=[TARGET, "income"]).iloc[:3].assign(unrelated=1)
    out, stderr = extract_and_predict(r.zip_path, rows, tmp_path)
    assert len(out) == 3 and "'income' is missing" in stderr


def test_schema_records_the_cleaning_recipe(base, tmp_path):
    inp, _, _ = base
    s = json.loads(
        zipfile.ZipFile(build_package(inp, tmp_path).zip_path).read("model/feature_schema.json")
    )
    assert "age" in s["cleaning"]["numeric_text_columns"]
    assert "signup" in s["cleaning"]["datetime_columns"]
    assert "signup" in [c["name"] for c in s["raw_columns"]]
    assert "signup_year" not in [c["name"] for c in s["raw_columns"]]  # derived, not supplied
    assert s["classes"] == ["high", "low"]


def test_the_library_of_a_new_plugin_is_pinned(tmp_path, monkeypatch):
    """The import name and the name on PyPI may differ, as with sklearn."""
    lib, info = tmp_path / "newboost", tmp_path / "new_boost_ml-1.2.dist-info"
    lib.mkdir()
    info.mkdir()
    (lib / "__init__.py").write_text("class Model: pass")
    (info / "METADATA").write_text("Metadata-Version: 2.1\nName: new-boost-ml\nVersion: 1.2\n")
    (info / "top_level.txt").write_text("newboost")
    monkeypatch.syspath_prepend(str(tmp_path))
    joblib.dump(importlib.import_module("newboost").Model(), tmp_path / "m.joblib")
    dists = packager.vendor(tmp_path / "stage", [tmp_path / "m.joblib"])
    assert "new-boost-ml==1.2" in packager._requirements(dists).split()


def test_the_zip_vendors_only_what_the_pickle_needs_and_pins_requirements(base, tmp_path):
    inp, _, _ = base
    r = build_package(inp, tmp_path)
    got = names(r.zip_path)
    assert "inference/automl_forge/core/transformers/boolean_map.py" in got
    assert not any(
        "agents/" in n or "api/" in n for n in got if n.startswith("inference/automl_forge")
    )
    reqs = zipfile.ZipFile(r.zip_path).read("inference/requirements.txt").decode().split()
    assert {x.split("==")[0] for x in reqs} >= {"pandas", "numpy", "scikit-learn", "joblib"}
    assert all("==" in x for x in reqs)


def test_a_broken_model_fails_the_self_test_and_leaves_no_zip(base, tmp_path, monkeypatch):
    inp, _, _ = base
    real = packager._stage

    def corrupt(p, stage):
        models = real(p, stage)
        (stage / "model" / "best_pipeline.joblib").write_bytes(b"not a pickle")
        return models

    monkeypatch.setattr(packager, "_stage", corrupt)
    with pytest.raises(PackageError, match="self-test failed"):
        build_package(inp, tmp_path)
    assert not list(tmp_path.glob("*.zip")) and not list(tmp_path.glob("_stage*"))


def test_unsafe_job_ids_and_missing_models_are_refused(base, tmp_path):
    inp, _, _ = base
    with pytest.raises(PackageError, match="unsafe job id"):
        build_package(replace(inp, job_id="../evil"), tmp_path)
    failed = [replace(r, status="failed", model_path=None) for r in inp.results]
    with pytest.raises(PackageError, match="no successful model"):
        build_package(replace(inp, results=failed), tmp_path)
