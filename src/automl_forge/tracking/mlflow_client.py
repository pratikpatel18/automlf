"""MLflow tracking: experiment `job-<id>`, a parent run per algorithm, a nested run per trial.

Every public method degrades gracefully: if MLflow is down or a call fails, it logs a warning,
returns None and training carries on (TESTING.md 5.7)."""

from __future__ import annotations

import os
import warnings
from typing import Any

import joblib
import mlflow
import pandas as pd
import structlog
from mlflow import MlflowClient
from mlflow.models import infer_signature

from automl_forge.core.agents.trainer import ModelResult

log = structlog.get_logger()


def reachable(uri: str) -> bool:
    """A dead HTTP server would otherwise stall every call on MLflow's own retries."""
    if not uri.startswith("http"):
        return True
    import httpx

    try:
        return httpx.get(f"{uri.rstrip('/')}/health", timeout=2).is_success
    except httpx.HTTPError:
        return False


class Tracker:
    def __init__(self, tracking_uri: str, job_id: str) -> None:
        self.uri = tracking_uri
        self.job_id = job_id
        self.experiment = f"job-{job_id}"
        self.model_name = f"job-{job_id}-best"
        self.enabled = False
        self.experiment_id = ""
        os.environ.setdefault("MLFLOW_HTTP_REQUEST_MAX_RETRIES", "1")
        os.environ.setdefault("MLFLOW_HTTP_REQUEST_TIMEOUT", "10")
        try:
            if not reachable(tracking_uri):
                raise ConnectionError(f"{tracking_uri} is not reachable")
            mlflow.set_tracking_uri(tracking_uri)
            self.experiment_id = mlflow.set_experiment(self.experiment).experiment_id
            self.enabled = True
        except Exception as exc:
            log.warning("mlflow_unavailable", uri=tracking_uri, error=str(exc))

    def log_algorithm(
        self,
        result: ModelResult,
        metric: str,
        X_example: pd.DataFrame | None = None,
    ) -> str | None:
        """Parent run for one algorithm. Returns its run id, or None when MLflow is unavailable."""
        if not self.enabled:
            return None
        try:
            return self._log_algorithm(result, metric, X_example)
        except Exception as exc:
            log.warning("mlflow_log_failed", algorithm=result.algorithm, error=str(exc))
            return None

    def _log_algorithm(
        self, result: ModelResult, metric: str, X_example: pd.DataFrame | None
    ) -> str:
        with mlflow.start_run(run_name=result.algorithm, experiment_id=self.experiment_id) as run:
            mlflow.set_tags(
                {
                    "algorithm": result.algorithm,
                    "status": result.status,
                    "tuning_stopped": result.tuning_stopped or "",
                    "error": result.error or "",
                }
            )
            mlflow.log_params(_flat(result.params))
            mlflow.log_metrics(
                _numbers(
                    {
                        f"cv_{metric}": result.cv_mean,
                        f"cv_{metric}_std": result.cv_std,
                        **{f"test_{k}": v for k, v in result.test_metrics.items()},
                        "fit_seconds": result.fit_seconds,
                        "latency_ms_per_1000": result.latency_ms_per_1000,
                        "size_bytes": result.size_bytes,
                        "n_trials": result.n_trials,
                        "n_pruned": result.n_pruned,
                    }
                )
            )
            for t in result.trials:
                with mlflow.start_run(run_name=f"trial-{t['number']}", nested=True):
                    mlflow.set_tag("state", t["state"])
                    mlflow.log_params(_flat(t["params"]))
                    mlflow.log_metrics(_numbers({f"cv_{metric}": t["cv_mean"]}))
            if result.model_path and X_example is not None:
                self._log_model(result.model_path, X_example)
            return run.info.run_id

    def _log_model(self, model_path: str, X_example: pd.DataFrame) -> None:
        model = joblib.load(model_path)  # the exact pipeline the trainer saved
        example = X_example.head(5)
        with warnings.catch_warnings():  # int columns with NaN: MLflow's schema warning, not ours
            warnings.simplefilter("ignore")
            mlflow.sklearn.log_model(
                model,
                "model",
                signature=infer_signature(example, model.predict(example)),
            )  # no input_example: MLflow has no login, and it would store rows of the user's data

    def register_champion(self, run_id: str) -> str | None:
        """Register the best run's model as `job-<id>-best` and point alias `champion` at it."""
        if not self.enabled:
            return None
        try:
            version = mlflow.register_model(f"runs:/{run_id}/model", self.model_name)
            MlflowClient(mlflow.get_tracking_uri()).set_registered_model_alias(
                self.model_name, "champion", version.version
            )
            return f"models:/{self.model_name}@champion"
        except Exception as exc:
            log.warning("mlflow_register_failed", error=str(exc))
            return None


def _flat(params: dict[str, Any]) -> dict[str, str]:
    return {k: str(v)[:500] for k, v in params.items()}  # MLflow caps param values at 500 chars


def _numbers(values: dict[str, Any]) -> dict[str, float]:
    return {k: float(v) for k, v in values.items() if v is not None}
