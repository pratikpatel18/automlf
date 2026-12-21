import hashlib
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
from automl_forge.core.schemas import CleaningOptions, OutputOptions, PreprocessingOptions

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


def make_input(tmp, task="binary", metric="roc_auc", keys=("logistic_regression", "random_forest")):
    raw = raw_frame()
    if task == "regression":
        raw[TARGET] = raw["income"] * 2 + np.random.default_rng(1).normal(0, 3, len(raw))
    res = clean(raw, TARGET, CleaningOptions())
    sp = split(res.df, TARGET, task, seed=1, cv_folds=3)
    Xtr, Xte, ytr, yte = apply_split(res.df, TARGET, sp)
    plugins = [registry.get(k) for k in keys]
    prep = preprocess(Xtr, ytr, res.column_types, task, PreprocessingOptions(), {}, plugins,
                      cv_folds=3, seed=1)  # fmt: skip
    runs = [train_algorithm(p, prep.make_pipeline, Xtr, ytr, Xte, yte, task, metric=metric,
                            cv_folds=3, seed=1, out_dir=tmp / "models") for p in plugins]  # fmt: skip
    ev = evaluate(runs, ytr, yte, task, metric)
    inp = PackageInput(
        job_id="t1", config={"seed": 1, "target": TARGET}, output=OutputOptions(),
        task_type=task, target=TARGET, metric=metric, cleaning=CleaningOptions().model_dump(),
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
        (dict(include_cleaned_data=False), [], ["data/cleaned_dataset.csv", "data/split_info.json", "notebook.ipynb"]),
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


@pytest.mark.parametrize("task", ["binary", "regression"])
def test_every_notebook_cell_runs_and_repeats_the_reported_score(base, tmp_path, task):
    metric = "accuracy" if task == "binary" else "rmse"
    inp = base[0] if task == "binary" else make_input(tmp_path, task, metric, ("ridge",))[0]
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
