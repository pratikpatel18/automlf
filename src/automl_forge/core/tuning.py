"""Hyper-parameter tuning and the time budget (ARCHITECTURE.md §10).

Trial 0 is always the plugin's default parameters and always runs, even over budget, so a tuned
model is never worse (in cross-validation) than the defaults. Further trials come from Optuna
(TPE + MedianPruner on fold-level scores) until `max_trials`, the timeout or a cancel.

`tune` knows nothing about pipelines: it is given `evaluate(params, on_fold) -> fold scores`,
which keeps it free of the Trainer (no import cycle) and easy to test.
"""

import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np
import optuna

from automl_forge.core import metrics
from automl_forge.core.registry.base import AlgorithmPlugin, TaskType

optuna.logging.set_verbosity(optuna.logging.WARNING)

RESERVE = 0.15  # share of the budget kept for compare, explain, report and package
Scores = list[float | None]
OnFold = Callable[[int, Scores], None]
Evaluate = Callable[[dict[str, Any], OnFold | None], Scores]
Stop = Literal["defaults_only", "max_trials", "timeout", "cancelled", "no_score"]


def per_algorithm_timeout(budget_minutes: int, n_algorithms: int, max_parallel: int) -> float:
    """Seconds one algorithm may spend tuning. Parallel trainers share the train budget."""
    train_budget = budget_minutes * 60 * (1 - RESERVE)
    return train_budget * min(max_parallel, n_algorithms) / n_algorithms


@dataclass
class TuningSpec:
    mode: Literal["optuna", "defaults_only"] = "defaults_only"
    timeout_seconds: float = 0.0
    max_trials: int = 50  # counts trial 0
    should_cancel: Callable[[], bool] = lambda: False
    on_trial: Callable[[int, float | None], None] | None = None  # (trials done, best cv so far)


@dataclass
class TuningOutcome:
    params: dict[str, Any]
    cv_scores: Scores
    n_trials: int = 0
    n_pruned: int = 0
    n_failed: int = 0
    stopped: Stop = "defaults_only"
    trials: list[dict[str, Any]] = field(default_factory=list)


def _mean(scores: Scores) -> float | None:
    ok = [s for s in scores if s is not None]
    return float(np.mean(ok)) if ok else None


def tune(
    plugin: AlgorithmPlugin,
    task: str,
    metric: str,
    seed: int,
    evaluate: Evaluate,
    spec: TuningSpec,
) -> TuningOutcome:
    started = time.monotonic()  # the timeout covers trial 0 as well
    task_type = TaskType(task)
    defaults = plugin.default_params(task_type)
    scores = evaluate(defaults, None)  # trial 0: never skipped, never pruned
    best_mean = _mean(scores)
    out = TuningOutcome(defaults, scores, 1, trials=[_record(0, defaults, best_mean, "complete")])
    if spec.on_trial:
        spec.on_trial(1, best_mean)
    if spec.mode == "defaults_only":
        return out
    if best_mean is None:  # the metric cannot be computed for this model, so nothing to optimise
        out.stopped = "no_score"
        return out
    deadline = started + spec.timeout_seconds
    if spec.max_trials <= 1:
        out.stopped = "max_trials"
        return out
    if time.monotonic() >= deadline or spec.should_cancel():
        out.stopped = "cancelled" if spec.should_cancel() else "timeout"
        return out

    sign = 1.0 if metrics.get(metric).greater_is_better else -1.0  # Optuna maximises sign*score
    reason: list[Stop] = []
    folds = len(scores)
    study = optuna.create_study(
        direction="maximize",
        sampler=optuna.samplers.TPESampler(seed=seed),
        pruner=optuna.pruners.MedianPruner(n_warmup_steps=max(0, min(2, folds - 2))),
    )

    def objective(trial: optuna.Trial) -> float:
        params = {**defaults, **plugin.search_space(trial, task_type)}

        def on_fold(i: int, partial: Scores) -> None:
            if spec.should_cancel():
                reason.append("cancelled")
            elif time.monotonic() >= deadline:
                reason.append("timeout")
            if reason:
                study.stop()
                raise optuna.TrialPruned()  # abort the trial in flight: bounds the overrun
            m = _mean(partial)
            if m is not None:
                trial.report(sign * m, i)
                if trial.should_prune():
                    raise optuna.TrialPruned()

        trial_scores = evaluate(params, on_fold)
        m = _mean(trial_scores)
        if m is None:
            raise optuna.TrialPruned()
        trial.set_user_attr("scores", trial_scores)
        return sign * m

    def progress(_: optuna.Study, frozen: optuna.trial.FrozenTrial) -> None:
        if spec.on_trial:
            done = out.n_trials + len(study.trials)
            tried = [
                t.value
                for t in study.trials
                if t.state == optuna.trial.TrialState.COMPLETE and t.value is not None
            ]  # already signed: higher is better
            spec.on_trial(done, sign * max([sign * best_mean, *tried]))

    study.optimize(
        objective,
        n_trials=spec.max_trials - 1,
        timeout=max(deadline - time.monotonic(), 0.001),
        catch=(Exception,),
        callbacks=[progress],
    )
    best_value = sign * best_mean
    for t in study.trials:
        state = t.state.name.lower()
        out.trials.append(_record(t.number + 1, {**defaults, **t.params}, _signed(t, sign), state))
        out.n_pruned += state == "pruned"
        out.n_failed += state == "fail"
        if (
            t.state == optuna.trial.TrialState.COMPLETE
            and t.value is not None
            and t.value > best_value
        ):
            best_value = t.value
            out.params = {**defaults, **t.params}
            out.cv_scores = t.user_attrs["scores"]
    out.n_trials += len(study.trials)
    out.stopped = (
        reason[0]
        if reason
        else ("max_trials" if len(study.trials) >= spec.max_trials - 1 else "timeout")
    )
    return out


def _signed(t: optuna.trial.FrozenTrial, sign: float) -> float:
    return sign * t.value if t.value is not None else float("-inf")


def _record(number: int, params: dict[str, Any], value: float | None, state: str) -> dict[str, Any]:
    return {"number": number, "params": params, "cv_mean": value, "state": state}
