"""The flow end to end with the in-memory store (no Postgres / MinIO) under Prefect's test harness."""

import threading
import time
import uuid
from pathlib import Path

import pytest
from prefect.testing.utilities import prefect_test_harness
from tests.unit.core.test_packager import raw_frame

from automl_forge.core.agents.trainer import ModelResult
from automl_forge.core.agents.trainer import train_algorithm as real_train
from automl_forge.core.job_config import JobConfig
from automl_forge.orchestration import tasks
from automl_forge.orchestration.flows import local_flow
from automl_forge.orchestration.store import JobSpec, Store
from automl_forge.orchestration.tasks import JobTimeout, RunState

ALGOS = ["logistic_regression", "decision_tree"]


@pytest.fixture(scope="module", autouse=True)
def harness():
    with prefect_test_harness():
        yield


@pytest.fixture(scope="module")
def csv(tmp_path_factory) -> Path:
    path = tmp_path_factory.mktemp("data") / "d.csv"
    raw_frame(n=240).to_csv(path, index=False)
    return path


def go(csv, tmp_path, store=None, target="y", **cfg):
    body = {"dataset_id": str(uuid.uuid4()), "target": target, "preset": "quick",
            "algorithms": ALGOS, "tuning": {"mode": "defaults_only"},
            "evaluation": {"cv_folds": 3},
            "explainability": {"enabled": True, "scope": "best", "local_samples": 0},
            "output": {"report_formats": ["html"]}, **cfg}  # fmt: skip
    spec = JobSpec("j1", JobConfig.model_validate(body), target, None, None, "t", csv)
    store = store or Store()
    state = local_flow(spec, tmp_path / "wd", store, return_state=True)
    return state, store


def stages(store):
    """Last recorded status of every stage."""
    out = {}
    for e in store.events:
        if e[0] == "stage":
            out[e[1]] = e[2]
    return out


def job(store):
    return [e for e in store.events if e[0] == "job" and e[1] != "running"][-1]


def test_a_clean_run_succeeds_with_all_ten_stages_and_persists_every_folder(csv, tmp_path):
    state, store = go(csv, tmp_path)
    assert state.is_completed() and state.result() == "succeeded"
    assert list(stages(store).values()) == ["succeeded"] * 10
    assert list(stages(store)) == ["load", "profile", "clean", "split", "preprocess", "train",
                                   "compare", "explain", "report", "package"]  # fmt: skip
    saved = {e[1] for e in store.events if e[0] == "files"}
    assert {"profile", "cleaning", "split", "plan", "evaluation", "models", "explain", "report"} <= saved  # fmt: skip
    assert any(e[0] == "export" for e in store.events)
    assert job(store)[1:] == ("succeeded", None, job(store)[3]) and job(store)[3] in ALGOS
    assert (tmp_path / "wd" / "export").glob("*.zip")


def test_a_failing_plugin_gives_partial_success_and_the_rest_continues(csv, tmp_path, monkeypatch):
    def flaky(plugin, *a, **k):
        if plugin.key == "decision_tree":
            return ModelResult("decision_tree", "failed", error="boom")
        return real_train(plugin, *a, **k)

    monkeypatch.setattr(tasks, "train_algorithm", flaky)
    state, store = go(csv, tmp_path)
    assert state.result() == "partial_success"
    assert set(stages(store).values()) == {"succeeded"}
    assert job(store)[3] == "logistic_regression"


def test_all_failing_gives_failed_and_skips_compare_explain_report_package(
    csv, tmp_path, monkeypatch
):
    monkeypatch.setattr(tasks, "train_algorithm",
                        lambda plugin, *a, **k: ModelResult(plugin.key, "failed", error="boom"))  # fmt: skip
    state, store = go(csv, tmp_path)
    assert state.is_failed() and "every algorithm failed" in state.message
    st = stages(store)
    assert st["train"] == "failed"
    assert [st[s] for s in ("compare", "explain", "report", "package")] == ["skipped"] * 4
    assert job(store)[1] == "failed" and "every algorithm failed" in job(store)[2]


def test_explainability_off_skips_only_the_explain_stage(csv, tmp_path):
    state, store = go(csv, tmp_path, explainability={"enabled": False})
    assert state.result() == "succeeded"
    assert stages(store)["explain"] == "skipped"
    assert sum(v == "succeeded" for v in stages(store).values()) == 9


class CancelOnFirstTrial(Store):
    def model_run_progress(self, algorithm, trials_done, best):
        super().model_run_progress(algorithm, trials_done, best)
        self.cancel = True


def test_cancel_during_training_stops_the_job_as_cancelled(csv, tmp_path):
    t0 = time.monotonic()
    state, store = go(csv, tmp_path, store=CancelOnFirstTrial(),
                      tuning={"mode": "optuna", "budget_minutes": 5, "max_trials_per_algorithm": 100})  # fmt: skip
    assert state.type.value == "CANCELLED"
    assert (
        time.monotonic() - t0 < 30 + 25
    )  # the 30 s promise, plus the cost of the stages before it
    st = stages(store)
    assert st["train"] == "failed" and st["compare"] == "skipped" and st["package"] == "skipped"
    assert job(store)[1] == "cancelled" and ("runs_cancelled",) in store.events


def test_a_job_cancelled_while_queued_never_runs_a_stage(csv, tmp_path):
    store = Store()
    store.cancel = True
    state, store = go(csv, tmp_path, store=store)
    assert state.type.value == "CANCELLED"
    assert set(stages(store).values()) == {"skipped"}
    assert ("job", "running") not in store.events


def test_a_transient_storage_error_is_retried(csv, tmp_path, monkeypatch):
    class Flaky(Store):
        attempts = 0

        def save_files(self, workdir, subdir):
            if subdir == "profile":
                Flaky.attempts += 1
                if Flaky.attempts == 1:
                    raise OSError("connection reset by MinIO")
            return super().save_files(workdir, subdir)

    monkeypatch.setattr(
        tasks, "persist_task", tasks.persist_task.with_options(retry_delay_seconds=0)
    )
    state, store = go(csv, tmp_path, store=Flaky())
    assert state.result() == "succeeded" and Flaky.attempts == 2


def test_two_trainers_overlap_in_time(csv, tmp_path, monkeypatch):
    spans, lock = {}, threading.Lock()

    def slow(plugin, *a, **k):
        start = time.monotonic()
        time.sleep(1.0)
        res = real_train(plugin, *a, **k)
        with lock:
            spans[plugin.key] = (start, time.monotonic())
        return res

    monkeypatch.setattr(tasks, "train_algorithm", slow)
    state, _ = go(csv, tmp_path, explainability={"enabled": False})
    assert state.result() == "succeeded"
    (a0, a1), (b0, b1) = spans["logistic_regression"], spans["decision_tree"]
    assert a0 < b1 and b0 < a1  # the intervals intersect


def test_a_bad_target_fails_with_a_readable_message(csv, tmp_path):
    state, store = go(csv, tmp_path, target="nope")
    assert state.is_failed()
    assert job(store)[1] == "failed" and "load:" in job(store)[2] and "nope" in job(store)[2]
    assert stages(store)["load"] == "failed" and stages(store)["package"] == "skipped"


def test_an_unexpected_error_does_not_leak_its_message(csv, tmp_path, monkeypatch):
    def broken(state):
        raise RuntimeError("secret /internal/path password=hunter2")

    monkeypatch.setattr(tasks, "profile", lambda df: broken(None))
    state, store = go(csv, tmp_path)
    assert state.is_failed()
    err = job(store)[2]
    assert "hunter2" not in err and "RuntimeError" in err and "profile:" in err


def test_the_global_deadline_turns_into_a_timeout(csv, tmp_path):
    spec = JobSpec("j", JobConfig.model_validate({"dataset_id": str(uuid.uuid4()), "target": "y"}),
                   "y", None, None)  # fmt: skip
    state = RunState(
        spec,
        Store(),
        tmp_path,
        __import__("automl_forge.common.config", fromlist=["x"]).get_settings(),
    )  # noqa: E501
    state.check_cancel()  # fine now
    state.deadline = time.monotonic() - 1
    with pytest.raises(JobTimeout):
        state.check_cancel()
    assert state.should_stop()


def test_local_cli_runs_the_flow_and_writes_the_artifacts(csv, tmp_path, capsys):
    from automl_forge.orchestration.flows import main

    out = tmp_path / "out"
    code = main(
        [
            "--local",
            str(csv),
            "--target",
            "y",
            "--preset",
            "quick",
            "-a",
            ALGOS[0],
            "--out",
            str(out),
        ]
    )
    assert code == 0
    assert "succeeded" in capsys.readouterr().out
    assert any(out.rglob("*.joblib"))
    assert main(["--local", str(csv), "--target", "nope", "--out", str(tmp_path / "bad")]) == 1
