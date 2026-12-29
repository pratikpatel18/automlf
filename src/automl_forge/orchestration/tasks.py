"""One Prefect task per pipeline stage (ARCHITECTURE.md §4).

The tasks share a `RunState` that carries the data between stages inside one worker process, so
no DataFrame is ever serialised. Each task writes its files into `state.workdir` using the same
layout as the artifacts bucket, then `persist_task` uploads that sub-folder. `stage()` is the only
place stage status is written, so the DB always matches what is running.
"""

from __future__ import annotations

import json
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import structlog
from prefect import task
from prefect.cache_policies import NO_CACHE

from automl_forge.common.config import Settings
from automl_forge.core import metrics, registry
from automl_forge.core.agents.cleaner import clean, save_cleaned
from automl_forge.core.agents.evaluator import evaluate, save_leaderboard, save_model_plots
from automl_forge.core.agents.explainer import ExplainResult, explain
from automl_forge.core.agents.ingestion import ingest
from automl_forge.core.agents.packager import PackageInput, build_package
from automl_forge.core.agents.preprocessor import preprocess
from automl_forge.core.agents.profiler import profile, suggest_task
from automl_forge.core.agents.reporter import ReportInput, generate_report
from automl_forge.core.agents.splitter import apply_split, save_split, split
from automl_forge.core.agents.trainer import ModelResult, train_algorithm
from automl_forge.core.eda import run_eda
from automl_forge.core.eda.report import render_report
from automl_forge.core.job_config import preset_algorithms
from automl_forge.core.loaders import detect_format, read_table
from automl_forge.core.tuning import TuningSpec, per_algorithm_timeout
from automl_forge.orchestration.store import JobSpec, Store
from automl_forge.tracking.mlflow_client import Tracker

log = structlog.get_logger()

CANCEL_POLL_SECONDS = 1.0


def _task(name: str, io: bool = False) -> Any:
    """A Prefect task that is never cached or persisted (the data stays in memory). `io=True`
    adds the I/O retries; ML errors are deterministic and are never retried."""
    retry = {"retries": 2, "retry_delay_seconds": [10, 30]} if io else {}
    return task(name=name, cache_policy=NO_CACHE, persist_result=False, **retry)  # type: ignore[call-overload]


class JobCancelled(Exception):
    pass


class JobTimeout(Exception):
    pass


class AllTrainersFailed(Exception):
    pass


class RunState:
    """Everything one run knows. Plain class (not a dataclass) so Prefect never walks into it."""

    def __init__(
        self,
        spec: JobSpec,
        store: Store,
        workdir: Path,
        settings: Settings,
        mlflow_uri: str | None = None,
    ) -> None:
        self.spec, self.store, self.workdir, self.settings = spec, store, workdir, settings
        self.cfg = spec.config
        self.mlflow_uri = mlflow_uri
        self.seed = self.cfg.data.seed
        self.task_type: str = spec.task_type or ""
        self.metric: str = spec.metric or self.cfg.evaluation.metric or ""
        budget = self.cfg.tuning.budget_minutes
        self.deadline = time.monotonic() + (budget * 1.5 + 10) * 60  # ARCHITECTURE.md §4
        self.warnings: list[dict[str, Any]] = []
        self.audit: list[Any] = []
        self._last_poll = 0.0
        self._cancelled = False
        self._lock = threading.Lock()
        # filled in by the stages
        self.df: Any = None
        self.profile: dict[str, Any] = {}
        self.clean: Any = None
        self.split: Any = None
        self.parts: tuple[Any, Any, Any, Any] | None = None  # X_train, X_test, y_train, y_test
        self.prep: Any = None
        self.results: list[ModelResult] = []
        self.evaluation: Any = None
        self.explain: ExplainResult | None = None
        self.eda_path: Path | None = None
        self.keys: list[str] = []
        self.stage = ""  # the stage that is running, for error messages
        self.started: set[str] = set()

    # -- cancellation and the global timeout ----------------------------------------------------
    def should_stop(self) -> bool:
        """Cheap enough to call between trials: the DB is asked at most once a second."""
        with self._lock:
            if not self._cancelled and time.monotonic() - self._last_poll >= CANCEL_POLL_SECONDS:
                self._last_poll = time.monotonic()
                self._cancelled = self.store.is_cancelled()
            return self._cancelled or time.monotonic() > self.deadline

    def check_cancel(self) -> None:
        self._last_poll = 0.0  # always ask at a stage boundary
        if self.should_stop():
            if self._cancelled:
                raise JobCancelled
            raise JobTimeout("the job exceeded its time limit")

    def data(self) -> tuple[Any, Any, Any, Any]:
        """(X_train, X_test, y_train, y_test); only valid after the split stage."""
        if self.parts is None:
            raise RuntimeError("the split stage has not run")
        return self.parts

    def add_audit(self, entries: list[Any]) -> None:
        self.audit += entries
        self.store.save_audit(entries)

    def out(self, *parts: str) -> Path:
        p = self.workdir.joinpath(*parts)
        p.parent.mkdir(parents=True, exist_ok=True)
        return p


@contextmanager
def stage(state: RunState, name: str) -> Iterator[None]:
    """`pending -> running -> succeeded | failed`. A cancel or timeout is a `failed` stage."""
    state.check_cancel()
    state.stage = name
    state.started.add(name)
    state.store.stage_start(name)
    try:
        yield
    except (JobCancelled, JobTimeout) as exc:
        state.store.stage_end(name, "failed", str(exc) or "cancelled")
        raise
    except Exception as exc:
        state.store.stage_end(name, "failed", f"{type(exc).__name__}: {exc}"[:500])
        raise
    state.store.stage_end(name, "succeeded")


# ---- stages ------------------------------------------------------------------------------------
@_task("persist", io=True)
def persist_task(state: RunState, subdir: str) -> None:
    state.store.save_files(state.workdir, subdir)


@_task("fetch-dataset", io=True)
def fetch_task(state: RunState) -> Path:
    return state.store.fetch_dataset(state.spec, state.workdir)


@_task("load")
def load_task(state: RunState) -> None:
    with stage(state, "load"):
        path = fetch_task(state)
        df = read_table(
            path,
            detect_format(path, path.name),
            max_rows=state.settings.max_rows,
            max_cols=state.settings.max_cols,
        )
        d, target = state.cfg.data, state.spec.target
        if not state.task_type and target in df:  # a missing target is reported by `ingest`
            state.task_type = suggest_task(df[target])["task_type"]
        state.df, audit = ingest(
            df,
            target=target,
            exclude_columns=d.exclude_columns,
            sample_rows=d.sample_rows,
            stratify=state.task_type != "regression",
            seed=state.seed,
            max_rows=state.settings.max_rows,
            max_cols=state.settings.max_cols,
        )
        state.add_audit(audit)
        state.metric = state.metric or metrics.default_metric(state.task_type)


@_task("profile")
def profile_task(state: RunState) -> None:
    with stage(state, "profile"):
        state.profile = profile(state.df)
        state.out("profile", "profile.json").write_text(
            json.dumps(state.profile, default=str), encoding="utf-8"
        )
        e = state.cfg.eda
        eda = run_eda(
            state.df,
            state.profile,
            target=state.spec.target,
            task_type=state.task_type,
            bivariate_on=e.bivariate,
            max_columns=e.max_columns,
            plot_sample_rows=e.plot_sample_rows,
            seed=state.seed,
        )
        state.out("profile", "eda.json").write_text(json.dumps(eda, default=str), encoding="utf-8")
        state.eda_path = state.out("profile", "eda_report.html")
        state.eda_path.write_text(
            render_report(eda, state.spec.name or state.spec.job_id, state.spec.target),
            encoding="utf-8",
        )
        persist_task(state, "profile")


@_task("clean")
def clean_task(state: RunState) -> None:
    with stage(state, "clean"):
        state.clean = clean(
            state.df, state.spec.target, state.cfg.cleaning, state.cfg.column_overrides
        )
        save_cleaned(state.clean, state.out("cleaning"))
        state.add_audit(state.clean.audit)
        persist_task(state, "cleaning")


@_task("split")
def split_task(state: RunState) -> None:
    with stage(state, "split"):
        ev = state.cfg.evaluation
        sp = split(
            state.clean.df,
            state.spec.target,
            state.task_type,
            test_size=ev.test_size,
            seed=state.seed,
            cv_folds=ev.cv_folds,
            leakage_action=state.cfg.cleaning.leakage_suspects,
        )
        state.split = sp
        state.parts = apply_split(state.clean.df, state.spec.target, sp)
        save_split(sp, state.out("split"))
        state.add_audit(sp.audit)
        state.warnings += sp.warnings
        persist_task(state, "split")


@_task("preprocess")
def preprocess_task(state: RunState) -> None:
    with stage(state, "preprocess"):
        X_train, _, y_train, _ = state.data()
        keys = state.cfg.algorithms or preset_algorithms(state.cfg.preset, state.task_type)
        state.keys = list(keys)
        types = {c: t for c, t in state.clean.column_types.items() if c in X_train.columns}
        state.prep = preprocess(
            X_train,
            y_train,
            types,
            state.task_type,
            state.cfg.preprocessing,
            state.cfg.column_overrides,
            [registry.get(k) for k in keys],  # type: ignore[misc]
            cv_folds=state.cfg.evaluation.cv_folds,
            seed=state.seed,
        )
        plan = state.prep.plan.to_dict()
        state.out("plan", "resolved_plan.json").write_text(
            json.dumps(plan, indent=2), encoding="utf-8"
        )
        state.store.set_plan(plan)
        state.add_audit(state.prep.audit)
        state.warnings += state.prep.plan.warnings
        persist_task(state, "plan")


@_task("train-algorithm")
def train_task(key: str, state: RunState) -> ModelResult:
    """Never raises for a model problem; `train_algorithm` returns a `failed` result instead."""
    X_train, X_test, y_train, y_test = state.data()
    tuning = state.cfg.tuning

    def on_trial(done: int, best: float | None) -> None:
        try:
            state.store.model_run_progress(key, done, best)
        except Exception as exc:  # a progress write must never stop a training run
            log.warning("progress_update_failed", algorithm=key, error=str(exc))

    spec = TuningSpec(
        tuning.mode,
        per_algorithm_timeout(
            tuning.budget_minutes, len(state.keys), state.settings.max_parallel_trainers
        ),
        tuning.max_trials_per_algorithm,
        state.should_stop,
        on_trial,
    )
    state.store.model_run_start(key)
    result = train_algorithm(
        registry.get(key),
        state.prep.make_pipeline,
        X_train,
        y_train,
        X_test,
        y_test,
        state.task_type,
        metric=state.metric,
        cv_folds=state.cfg.evaluation.cv_folds,
        seed=state.seed,
        out_dir=state.out("models"),
        tuning=spec,
    )
    state.store.model_run_finish(key, result, None)
    return result


@_task("compare")
def compare_task(state: RunState) -> None:
    _, X_test, y_train, y_test = state.data()
    with stage(state, "compare"):
        ev = evaluate(state.results, y_train, y_test, state.task_type, state.metric)
        state.evaluation = ev
        save_leaderboard(ev, state.out("evaluation"))
        save_model_plots(
            state.results, X_test, y_test, state.task_type, state.out("evaluation", "plots")
        )
        state.warnings += ev.warnings
        ids: dict[str, str | None] = {}
        if state.mlflow_uri:  # Tracker degrades to a warning when MLflow is down
            tracker = Tracker(state.mlflow_uri, state.spec.job_id)
            ids = {
                r.algorithm: tracker.log_algorithm(r, state.metric, state.data()[0])
                for r in state.results
            }
            if ev.best and ids.get(ev.best):
                tracker.register_champion(ids[ev.best])  # type: ignore[arg-type]
            state.store.set_experiment(tracker.experiment_id or None)
        state.store.model_runs_ranked({i["algorithm_key"]: i["rank"] for i in ev.items}, ids)
        set_scores = getattr(state.store, "set_test_scores", None)
        if set_scores:
            set_scores({i["algorithm_key"]: i["test_score"] for i in ev.items})
        persist_task(state, "evaluation")
        persist_task(state, "models")


@_task("explain")
def explain_task(state: RunState) -> None:
    opts = state.cfg.explainability
    if not opts.enabled:
        state.started.add("explain")
        state.store.stage_end("explain", "skipped", "explainability is disabled")
        return
    _, X_test, _, y_test = state.data()
    with stage(state, "explain"):
        state.explain = explain(
            [i["algorithm_key"] for i in state.evaluation.items],
            state.results,
            X_test,
            y_test,
            state.task_type,
            opts,
            state.out("explain"),
            seed=state.seed,
        )
        state.add_audit(state.explain.audit)
        persist_task(state, "explain")


@_task("report")
def report_task(state: RunState) -> None:
    with stage(state, "report"):
        if state.split is None:
            raise RuntimeError("the split stage has not run")
        cfg = state.cfg.model_dump(mode="json")
        inp = ReportInput(
            title=state.spec.name or state.spec.job_id,
            target=state.spec.target,
            task_type=state.task_type,
            metric=state.metric,
            config=cfg,
            profile=state.profile,
            plan=state.prep.plan.to_dict(),
            audit=state.audit,
            evaluation=state.evaluation,
            explain=state.explain or ExplainResult("skipped", "explainability is disabled"),
            split={"n_train": len(state.split.train_idx), "n_test": len(state.split.test_idx)},
            seed=state.seed,
            warnings=state.warnings,
            eval_plots_dir=state.out("evaluation", "plots"),
        )
        rep = generate_report(inp, list(state.cfg.output.report_formats), state.out("report"))
        state.add_audit(rep.audit)
        state.warnings += [{"code": "report", "message": w} for w in rep.warnings]
        persist_task(state, "report")


@_task("upload-export", io=True)
def upload_export_task(state: RunState, zip_path: Path, sha256: str) -> None:
    state.store.save_export(zip_path, sha256)


@_task("package")
def package_task(state: RunState) -> None:
    with stage(state, "package"):
        X_train = state.data()[0]
        raw = state.df.drop(columns=[state.spec.target]).head(5)
        cfg = state.cfg.model_dump(mode="json")
        pkg = build_package(
            PackageInput(
                job_id=state.spec.job_id,
                config=cfg,
                output=state.cfg.output,
                task_type=state.task_type,
                target=state.spec.target,
                metric=state.metric,
                cleaning=cfg["cleaning"],
                column_types=state.clean.column_types,
                audit=state.audit,
                plan=state.prep.plan.to_dict(),
                evaluation=state.evaluation,
                results=state.results,
                X_train=X_train,
                raw_sample=raw,
                cleaned_df=state.clean.df,
                split_info=state.out("split", "split_indices.json"),
                report_dir=state.workdir / "report",
                eda_report=state.eda_path,
                eval_plots_dir=state.workdir / "evaluation" / "plots",
                explain_dir=state.workdir / "explain",
            ),
            state.workdir / "export",
        )
        upload_export_task(state, pkg.zip_path, pkg.sha256)
