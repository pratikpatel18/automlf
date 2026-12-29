"""The AutoML flow (ARCHITECTURE.md §4): ten stages, concurrent training, live status.

`automl_flow(job_id)` is what the worker runs: it reads the job from Postgres and reports to
Postgres and MinIO. `local_flow(spec, ...)` runs the same pipeline with an in-memory store, so
it needs no database or object store (it still needs a Prefect API; `prefect_test_harness` or an
ephemeral local one both work).

A job that fails or is cancelled is a *domain* outcome, recorded in `jobs.status`; the Prefect run
shows the same (Failed / Cancelled), but the flow never raises for it.
"""

from __future__ import annotations

import os
import shutil
import tempfile
from pathlib import Path
from typing import Any

import structlog
from prefect import flow, unmapped
from prefect.settings import PREFECT_API_URL, temporary_settings
from prefect.states import Cancelled, Failed
from prefect.task_runners import ThreadPoolTaskRunner

from automl_forge.common.config import Settings, get_settings
from automl_forge.common.enums import STAGE_ORDER, JobStatus
from automl_forge.common.errors import InvalidStateTransition
from automl_forge.core.agents.cleaner import CleaningError
from automl_forge.core.agents.profiler import ProfileError, TargetError
from automl_forge.core.agents.splitter import SplitError
from automl_forge.core.agents.trainer import ModelResult
from automl_forge.core.loaders import InvalidDataError, UnsupportedFileError
from automl_forge.core.planning import PlanValidationError
from automl_forge.orchestration.store import DbStore, JobSpec, Store
from automl_forge.orchestration.tasks import (
    AllTrainersFailed,
    JobCancelled,
    JobTimeout,
    RunState,
    clean_task,
    compare_task,
    explain_task,
    load_task,
    package_task,
    preprocess_task,
    profile_task,
    report_task,
    split_task,
    stage,
    train_task,
)

log = structlog.get_logger()
# Errors whose message is written for the user. Anything else is logged and shown generically.
EXPECTED = (
    UnsupportedFileError, InvalidDataError, ProfileError, TargetError, CleaningError,
    SplitError, PlanValidationError, ValueError,
)  # fmt: skip


def train_stage(state: RunState) -> None:
    """Concurrent `train_task.map`; the pool size is `MAX_PARALLEL_TRAINERS`."""
    with stage(state, "train"):
        raw = train_task.map(state.keys, unmapped(state)).result(raise_on_failure=False)
        state.results = []
        for key, r in zip(state.keys, raw, strict=True):
            if not isinstance(r, ModelResult):  # the task itself broke, not the model
                r = ModelResult(key, "failed", error=f"{type(r).__name__}: {r}"[:500])
                state.store.model_run_finish(key, r, None)
            state.results.append(r)
        state.check_cancel()  # trainers stop quietly on a cancel; turn that into the outcome
        if not any(r.status == "succeeded" for r in state.results):
            why = "; ".join(f"{r.algorithm}: {r.error}" for r in state.results)
            raise AllTrainersFailed(f"every algorithm failed ({why})"[:1500])


def _skip_unstarted(state: RunState) -> None:
    """Stages that never started (a failure or a cancel came first) end as `skipped`."""
    for name in STAGE_ORDER:
        if name not in state.started:
            state.store.stage_end(name, "skipped", "not run")


def run_pipeline(state: RunState) -> tuple[JobStatus, str | None]:
    """Runs all stages and records the outcome. Never raises for a job problem."""
    store = state.store
    store.init_stages()
    if store.is_cancelled():  # cancelled while it was still queued
        _skip_unstarted(state)
        store.finish(JobStatus.CANCELLED)
        return JobStatus.CANCELLED, None
    try:
        store.start()
    except InvalidStateTransition:  # cancelled a moment ago, still in the queue
        return JobStatus.CANCELLED, None
    try:
        for t in (load_task, profile_task, clean_task, split_task, preprocess_task):
            t(state)
        train_stage(state)
        for t in (compare_task, explain_task, report_task, package_task):
            t(state)
    except JobCancelled:
        store.cancel_open_runs()
        status, error = JobStatus.CANCELLED, None
    except JobTimeout as exc:
        store.cancel_open_runs()
        status, error = JobStatus.FAILED, str(exc)
    except AllTrainersFailed as exc:
        status, error = JobStatus.FAILED, str(exc)
    except EXPECTED as exc:
        status, error = JobStatus.FAILED, f"{state.stage}: {exc}"
    except Exception as exc:
        log.exception("job_failed", job_id=state.spec.job_id, stage=state.stage)
        status = JobStatus.FAILED
        error = f"{state.stage}: unexpected {type(exc).__name__} (see the worker log)"
    else:
        failed = any(r.status != "succeeded" for r in state.results)
        status, error = (JobStatus.PARTIAL_SUCCESS if failed else JobStatus.SUCCEEDED), None
    _skip_unstarted(state)
    best = state.evaluation.best if state.evaluation and status in OK else None
    score = next((i["test_score"] for i in state.evaluation.items[:1]), None) if best else None
    store.finish(status, error=error, best_algorithm=best, best_score=score,
                 warnings=state.warnings)  # fmt: skip
    return status, error


OK = {JobStatus.SUCCEEDED, JobStatus.PARTIAL_SUCCESS}


def _final(status: JobStatus, error: str | None) -> Any:
    if status == JobStatus.FAILED:
        return Failed(message=error or "job failed")
    if status == JobStatus.CANCELLED:
        return Cancelled(message="job cancelled")
    return status.value


def _runner() -> Any:
    return ThreadPoolTaskRunner(max_workers=get_settings().max_parallel_trainers)


# shortcut: the global timeout (budget x 1.5 + 10 min) is enforced between trials and stages
# (RunState.deadline), not by killing a hung stage; add a Prefect `timeout_seconds` if one hangs.
@flow(name="automl-flow", task_runner=_runner())
def automl_flow(job_id: str) -> Any:
    settings = get_settings()
    store = DbStore(job_id, settings)
    with store.working():
        if store.is_over():  # cancelled (and maybe deleted) while this run waited
            return Cancelled(message="the job ended before this run started")
        spec = store.load_spec()
        workdir = Path(tempfile.mkdtemp(prefix=f"automl_{job_id}_"))
        try:
            state = RunState(spec, store, workdir, settings, settings.mlflow_tracking_uri)
            return _final(*run_pipeline(state))
        finally:
            shutil.rmtree(workdir, ignore_errors=True)


@flow(name="automl-flow-local", task_runner=_runner())
def local_flow(
    spec: Any,
    workdir: Any,
    store: Any = None,
    mlflow_uri: str | None = None,
    settings: Any = None,
) -> Any:
    """`spec`: a JobSpec with `file` set. `store` defaults to the in-memory `Store`."""
    st: Store = store or Store()
    state = RunState(spec, st, Path(workdir), settings or get_settings(), mlflow_uri)
    return _final(*run_pipeline(state))


def main(argv: list[str] | None = None) -> int:
    """`python -m automl_forge.orchestration.flows --local data.csv --target Churn`: the whole
    flow on one file, no Postgres or MinIO. Results go to `--out` in the artifacts layout.
    `--config config.yaml` instead of `--target` repeats the job of an exported ZIP."""
    import argparse
    import uuid

    import yaml  # type: ignore[import-untyped]

    from automl_forge.core.job_config import JobConfig

    ap = argparse.ArgumentParser(description=main.__doc__)
    ap.add_argument("--local", type=Path, required=True, metavar="FILE")
    what = ap.add_mutually_exclusive_group(required=True)
    what.add_argument("--target")
    what.add_argument("--config", type=Path, metavar="FILE", help="the config.yaml of a ZIP")
    ap.add_argument("--out", type=Path)
    ap.add_argument("--preset", default="balanced", help="with --target only")
    ap.add_argument("-a", "--algorithm", action="append", metavar="KEY")
    ap.add_argument("--mlflow-uri")
    ap.add_argument("--budget", type=int, metavar="MIN", help="tuning budget in minutes")
    ap.add_argument("--metric", help="ranking metric (default: the task's default)")
    ap.add_argument("--cv-folds", type=int, metavar="K")
    args = ap.parse_args(argv)
    out = args.out or Path("runs/flow") / args.local.stem
    body: dict[str, Any] = {"dataset_id": str(uuid.uuid4()), "target": args.target,
                            "preset": args.preset, "tuning": {}, "evaluation": {}}  # fmt: skip
    if args.config:
        body = yaml.safe_load(args.config.read_text(encoding="utf-8"))["config"]
    if args.algorithm:
        body["algorithms"] = args.algorithm
    if args.budget:
        body["tuning"]["budget_minutes"] = args.budget
    evaluation = {"metric": args.metric, "cv_folds": args.cv_folds}
    body["evaluation"].update({k: v for k, v in evaluation.items() if v})
    cfg = JobConfig.model_validate(body)
    spec = JobSpec(out.name, cfg, cfg.target, cfg.task_type, None, args.local.stem, args.local)
    store = Store()
    state: Any = local_flow(spec, out, store, args.mlflow_uri, return_state=True)
    for e in store.events:
        if e[0] == "stage" and e[2] != "pending":
            print(f"  {e[1]:11} {e[2]:10} {e[3] if len(e) > 3 else ''}")
    print(f"{state.type.value}: {state.message or state.result()}\nwritten to {out}")
    return 0 if state.is_completed() else 1


if __name__ == "__main__":
    # `.env` names the Prefect server inside Docker. Outside, Prefect starts a small one of its own,
    # unless the shell names one (scripts/benchmark.py does).
    with temporary_settings({PREFECT_API_URL: os.environ.get("PREFECT_API_URL")}):
        raise SystemExit(main())

__all__ = ["JobSpec", "Settings", "automl_flow", "local_flow", "run_pipeline"]
