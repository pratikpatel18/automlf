import mlflow
import pytest
from mlflow import MlflowClient
from tests.unit.core.test_trainer import run, setup

from automl_forge.core.agents.trainer import ModelResult
from automl_forge.core.tuning import TuningSpec
from automl_forge.tracking.mlflow_client import Tracker


@pytest.fixture
def tracked(tmp_path):
    plugins, prep, data = setup("binary", algos=("logistic_regression",))
    res = run(plugins[0], prep, data, "binary", out_dir=tmp_path / "m",
              tuning=TuningSpec("optuna", 20, 4))  # fmt: skip
    tracker = Tracker((tmp_path / "mlruns").as_uri(), "j1")
    run_id = tracker.log_algorithm(res, "roc_auc", data[0])
    return tracker, res, run_id


def test_parent_run_has_one_nested_run_per_trial(tracked):
    tracker, res, run_id = tracked
    client = MlflowClient()
    exp = client.get_experiment_by_name("job-j1")
    runs = client.search_runs([exp.experiment_id])
    nested = [r for r in runs if r.data.tags.get("mlflow.parentRunId") == run_id]
    assert len(nested) == res.n_trials == len(res.trials)
    parent = client.get_run(run_id)
    assert parent.data.metrics["cv_roc_auc"] == pytest.approx(res.cv_mean)
    assert "test_roc_auc" in parent.data.metrics
    assert parent.data.tags["algorithm"] == "logistic_regression"


def test_model_is_logged_with_a_signature_but_no_rows_of_the_data(tracked):
    _, _, run_id = tracked
    info = mlflow.models.get_model_info(f"runs:/{run_id}/model")
    assert info.signature is not None
    assert info.saved_input_example_info is None


def test_register_champion_sets_the_alias(tracked):
    tracker, _, run_id = tracked
    assert tracker.register_champion(run_id) == "models:/job-j1-best@champion"
    mv = MlflowClient().get_model_version_by_alias("job-j1-best", "champion")
    assert mv.run_id == run_id


def test_mlflow_down_logs_a_warning_and_returns_none(tmp_path):
    tracker = Tracker("http://127.0.0.1:9", "j2")  # nothing listens on the discard port
    assert not tracker.enabled
    assert tracker.log_algorithm(ModelResult("x", "failed"), "roc_auc") is None
    assert tracker.register_champion("abc") is None


def test_a_logging_error_does_not_raise(tracked):
    tracker, res, _ = tracked
    res.trials = [{"number": 1}]  # malformed: _log_algorithm raises KeyError inside
    assert tracker.log_algorithm(res, "roc_auc") is None
