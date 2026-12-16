import uuid
from datetime import datetime

from sqlalchemy import CHAR, BigInteger, ForeignKey, Index, String, Text, func, text
from sqlalchemy.orm import Mapped, mapped_column

from automl_forge.db.base import Base, created_at


class Dataset(Base):
    __tablename__ = "datasets"
    __table_args__ = (
        Index("ix_datasets_owner_created", "owner_id", text("created_at DESC")),
        Index("ix_datasets_owner_sha256", "owner_id", "sha256"),
    )

    id: Mapped[uuid.UUID] = mapped_column(primary_key=True, default=uuid.uuid4)
    owner_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("users.id", ondelete="CASCADE"))
    name: Mapped[str] = mapped_column(String(200))
    original_filename: Mapped[str] = mapped_column(String(255))
    file_format: Mapped[str] = mapped_column(String(10))
    size_bytes: Mapped[int] = mapped_column(BigInteger)
    sha256: Mapped[str] = mapped_column(CHAR(64))
    raw_key: Mapped[str] = mapped_column(Text)
    parquet_key: Mapped[str | None] = mapped_column(Text)
    n_rows: Mapped[int | None]
    n_cols: Mapped[int | None]
    schema: Mapped[list | None]
    profile_summary: Mapped[dict | None]
    status: Mapped[str] = mapped_column(String(16), default="uploaded", server_default="uploaded")
    error: Mapped[str | None] = mapped_column(Text)
    created_at: Mapped[datetime] = created_at()


class MenuPreset(Base):
    __tablename__ = "menu_presets"

    id: Mapped[uuid.UUID] = mapped_column(primary_key=True, default=uuid.uuid4)
    owner_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("users.id", ondelete="CASCADE"))
    name: Mapped[str] = mapped_column(String(100))
    config: Mapped[dict]
    created_at: Mapped[datetime] = created_at()
    updated_at: Mapped[datetime] = mapped_column(server_default=func.now(), onupdate=func.now())

    __table_args__ = (Index("uq_menu_presets_owner_name", "owner_id", "name", unique=True),)
