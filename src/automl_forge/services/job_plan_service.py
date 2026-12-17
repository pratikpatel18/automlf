"""Menu and plan preview for a stored dataset (no compute job is created)."""

import io
import uuid
from typing import Any

import pandas as pd
import pyarrow.parquet as pq
from sqlalchemy.orm import Session

from automl_forge.common.config import Settings
from automl_forge.common.errors import ValidationFailed
from automl_forge.core.job_config import JobConfig
from automl_forge.core.jobplan import PREVIEW_MAX_ROWS, plan_job
from automl_forge.core.menu import build_menu
from automl_forge.db.models import User
from automl_forge.db.repositories import PresetRepository
from automl_forge.services.dataset_service import DatasetService
from automl_forge.storage.s3 import S3Storage


class JobPlanService:
    def __init__(self, session: Session, settings: Settings, storage: S3Storage):
        self.datasets = DatasetService(session, settings, storage)
        self.presets = PresetRepository(session)

    def menu(self, owner: User, dataset_id: uuid.UUID | None, target: str | None) -> dict[str, Any]:
        dataset = self.datasets.get(owner, dataset_id) if dataset_id else None
        task = None
        if dataset and target:
            task = self.datasets.target_suggestion(owner, dataset.id, target)["task_type"]
        saved = [
            {"id": str(p.id), "name": p.name} for p in self.presets.list(owner.id, limit=100)[0]
        ]
        summary = (dataset.profile_summary if dataset else None) or {}
        return build_menu(summary, (dataset.n_rows if dataset else 0) or 0, task, saved)

    def plan(self, owner: User, config: JobConfig) -> dict[str, Any]:
        dataset = self.datasets.get(owner, config.dataset_id)
        data = self.datasets.storage.download(
            self.datasets.settings.s3_bucket_datasets, dataset.parquet_key or ""
        )
        # shortcut: reads the whole Parquet, then samples; read by row group for huge files
        df: pd.DataFrame = pq.read_table(io.BytesIO(data)).to_pandas()
        if len(df) > 20 * PREVIEW_MAX_ROWS:
            raise ValidationFailed("This dataset is too large for a plan preview.")
        return plan_job(df, config)
