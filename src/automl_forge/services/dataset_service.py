import hashlib
import io
import json
import re
import uuid
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq
import structlog
from sqlalchemy.orm import Session

from automl_forge.common.config import Settings
from automl_forge.common.errors import NotFoundError, UnsupportedMediaError, ValidationFailed
from automl_forge.core.agents.profiler import (
    TargetError,
    column_warnings,
    light_profile,
    suggest_task,
)
from automl_forge.core.loaders import (
    InvalidDataError,
    UnsupportedFileError,
    detect_format,
    read_table,
)
from automl_forge.db.models import Dataset, User
from automl_forge.db.repositories import DatasetRepository
from automl_forge.services.audit import record_event
from automl_forge.storage.s3 import S3Storage

log = structlog.get_logger()
CONTENT_TYPES = {
    "csv": "text/csv",
    "xlsx": "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    "parquet": "application/vnd.apache.parquet",
}


def safe_filename(name: str) -> str:
    """Display-only name: no directories, no control characters (S-UP-3)."""
    base = re.split(r"[\\/]", name)[-1]
    base = re.sub(r"[\x00-\x1f\x7f]", "", base).strip().lstrip(".")
    return base[:255] or "upload"


class DatasetService:
    def __init__(self, session: Session, settings: Settings, storage: S3Storage):
        self.session = session
        self.settings = settings
        self.storage = storage
        self.repo = DatasetRepository(session)

    def upload(
        self,
        owner: User,
        path: Path,
        filename: str,
        name: str | None = None,
        ip: str | None = None,
        user_agent: str | None = None,
    ) -> tuple[Dataset, uuid.UUID | None]:
        """Validate, convert to Parquet, store both files and the metadata row.

        `path` is a server-side temp copy of the upload. Nothing about it is trusted.
        Returns the dataset and the id of an earlier upload with identical bytes, if any.
        """
        filename = safe_filename(filename)
        try:
            fmt = detect_format(path, filename)
            df = read_table(
                path, fmt, max_rows=self.settings.max_rows, max_cols=self.settings.max_cols
            )
        except UnsupportedFileError as exc:
            raise UnsupportedMediaError(str(exc)) from exc
        except InvalidDataError as exc:
            raise ValidationFailed(str(exc)) from exc

        schema, profile = light_profile(df, self.settings.light_profile_sample_rows)
        parquet_bytes = io.BytesIO()
        try:
            df.to_parquet(parquet_bytes, engine="pyarrow", index=False)
        except Exception as exc:  # e.g. a column pyarrow cannot represent
            raise ValidationFailed(f"The data cannot be stored as Parquet: {exc}"[:300]) from exc
        parquet_bytes.seek(0)

        sha = _sha256(path)
        dataset_id = uuid.uuid4()
        prefix = f"{owner.id}/{dataset_id}"
        raw_key, parquet_key = f"{prefix}/raw.{fmt}", f"{prefix}/data.parquet"
        bucket = self.settings.s3_bucket_datasets

        duplicate = self.repo.find_duplicate(owner.id, sha)
        uploaded: list[str] = []
        try:
            with path.open("rb") as raw:
                self.storage.upload(bucket, raw_key, raw, CONTENT_TYPES[fmt])
            uploaded.append(raw_key)
            self.storage.upload(bucket, parquet_key, parquet_bytes, CONTENT_TYPES["parquet"])
            uploaded.append(parquet_key)
            dataset = self.repo.add(
                Dataset(
                    id=dataset_id,
                    owner_id=owner.id,
                    name=(name or Path(filename).stem)[:200],
                    original_filename=filename,
                    file_format=fmt,
                    size_bytes=path.stat().st_size,
                    sha256=sha,
                    raw_key=raw_key,
                    parquet_key=parquet_key,
                    n_rows=len(df),
                    n_cols=df.shape[1],
                    schema=schema,
                    profile_summary=profile,
                    status="ready",
                )
            )
            record_event(
                self.session,
                owner.id,
                "dataset_upload",
                ip,
                user_agent,
                {
                    "dataset_id": str(dataset_id),
                    "format": fmt,
                    "rows": len(df),
                    "cols": df.shape[1],
                },
            )
            self.session.commit()
        except Exception:
            self.session.rollback()
            for key in uploaded:  # do not leave orphaned objects behind
                try:
                    self.storage.delete(bucket, key)
                except Exception:
                    log.warning("orphan_cleanup_failed", key=key)
            raise
        return dataset, duplicate.id if duplicate else None

    def get(self, owner: User, dataset_id: uuid.UUID) -> Dataset:
        dataset = self.repo.get(dataset_id, owner.id)
        if dataset is None:
            raise NotFoundError("Dataset not found")
        return dataset

    def list(self, owner: User, limit: int, offset: int) -> tuple[list[Dataset], int]:
        return self.repo.list(owner.id, limit, offset)

    def preview(self, owner: User, dataset_id: uuid.UUID, rows: int) -> dict[str, Any]:
        dataset = self.get(owner, dataset_id)
        data = self.storage.download(self.settings.s3_bucket_datasets, dataset.parquet_key or "")
        # shortcut: downloads the whole Parquet to read the first rows; use ranged reads if slow
        batch = next(pq.ParquetFile(io.BytesIO(data)).iter_batches(batch_size=rows))
        head = batch.to_pandas().head(rows)
        parsed = json.loads(head.to_json(orient="split", date_format="iso"))  # NaN -> null
        return {"columns": parsed["columns"], "rows": parsed["data"]}

    def target_suggestion(self, owner: User, dataset_id: uuid.UUID, target: str) -> dict[str, Any]:
        """Task type, class balance and warnings for a target (stored Parquet + light profile)."""
        dataset = self.get(owner, dataset_id)
        summary = dataset.profile_summary or {}
        if target not in {c["name"] for c in summary.get("columns", [])}:
            raise ValidationFailed(f"Unknown column: {target}")
        data = self.storage.download(self.settings.s3_bucket_datasets, dataset.parquet_key or "")
        y = pq.read_table(io.BytesIO(data), columns=[target]).to_pandas()[target]
        try:
            info = suggest_task(y)
        except TargetError as exc:
            raise ValidationFailed(str(exc)) from exc
        info["warnings"] += column_warnings(summary, target)
        return info

    def delete(self, owner: User, dataset_id: uuid.UUID, ip: str | None, ua: str | None) -> None:
        """Soft delete; `scripts/cleanup_storage.py` removes the objects later (DATABASE.md §6)."""
        dataset = self.get(owner, dataset_id)
        dataset.status = "deleted"
        record_event(
            self.session, owner.id, "dataset_delete", ip, ua, {"dataset_id": str(dataset_id)}
        )
        self.session.commit()


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()
