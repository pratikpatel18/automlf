"""Loads a deployed model once and keeps the most recently used few in memory (LRU).

The model comes from the MLflow registry (`models:/job-<id>-best@champion`), the feature schema
from the job's export ZIP. Only files this platform produced are ever loaded (S-UP-5)."""

import importlib.util
import io
import json
import threading
import zipfile
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType
from typing import Any

import mlflow
import mlflow.sklearn
from sqlalchemy.orm import Session

import automl_forge
from automl_forge.common.config import Settings
from automl_forge.common.errors import ServiceUnavailableError
from automl_forge.db.models import Deployment, Export
from automl_forge.storage.s3 import S3Storage

_PREDICT = Path(automl_forge.__file__).parent / "core" / "templates" / "inference" / "predict.py"
_module: ModuleType | None = None


def predict_module() -> ModuleType:
    """The very `predict.py` that ships in the export ZIP, so serving cleans rows exactly like
    the downloaded model does (one implementation, no train/serve skew)."""
    global _module
    if _module is None:
        spec = importlib.util.spec_from_file_location("automl_predict", _PREDICT)
        if spec is None or spec.loader is None:
            raise RuntimeError(f"cannot load {_PREDICT}")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        _module = mod
    return _module


@dataclass
class Loaded:
    model: Any
    schema: dict[str, Any]
    model_uri: str


class ModelCache:
    def __init__(self, settings: Settings, storage: S3Storage):
        self.settings, self.storage = settings, storage
        self._items: OrderedDict[str, Loaded] = OrderedDict()
        self._lock = threading.Lock()

    def get(self, dep: Deployment, session: Session) -> Loaded:
        key = str(dep.id)
        with self._lock:  # shortcut: one lock for all loads; fine for a handful of deployments
            if key in self._items:
                self._items.move_to_end(key)
                return self._items[key]
            loaded = self._load(dep, session)
            self._items[key] = loaded
            while len(self._items) > self.settings.serve_cache_size:
                self._items.popitem(last=False)
            return loaded

    def evict(self, deployment_id: str) -> None:
        with self._lock:
            self._items.pop(deployment_id, None)

    def _load(self, dep: Deployment, session: Session) -> Loaded:
        export = session.get(Export, dep.job_id)
        if export is None:
            raise ServiceUnavailableError("The model files of this deployment are gone")
        try:
            mlflow.set_tracking_uri(self.settings.mlflow_tracking_uri)
            model = mlflow.sklearn.load_model(dep.mlflow_model_uri)
            blob = self.storage.download(self.settings.s3_bucket_exports, export.storage_key)
            with zipfile.ZipFile(io.BytesIO(blob)) as z:
                schema = json.loads(z.read("model/feature_schema.json"))
        except Exception as exc:  # registry or storage down: the caller may retry
            raise ServiceUnavailableError("The model could not be loaded right now") from exc
        return Loaded(model, schema, dep.mlflow_model_uri)
