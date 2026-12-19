import uuid
from typing import Any

from pydantic import ValidationError
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from automl_forge.common.errors import ConflictError, NotFoundError, ValidationFailed
from automl_forge.core.job_config import JobConfig
from automl_forge.db.models import MenuPreset, User
from automl_forge.db.repositories import PresetRepository
from automl_forge.services.audit import record_event

NOT_ALLOWED = ("dataset_id", "target", "name")  # these belong to one job, not to a saved setup
MAX_PRESETS_PER_USER = 50


def check_config(config: dict[str, Any]) -> dict[str, Any]:
    """The partial config must be a valid JobConfig once dataset_id and target are added."""
    bad = [k for k in NOT_ALLOWED if k in config]
    if bad:
        raise ValidationFailed(f"A saved preset cannot contain: {', '.join(bad)}")
    try:
        JobConfig.model_validate({**config, "dataset_id": uuid.UUID(int=0), "target": "_"})
    except ValidationError as exc:
        errors = [
            {"field": ".".join(str(p) for p in e["loc"]), "message": e["msg"]} for e in exc.errors()
        ]
        raise ValidationFailed("Invalid preset configuration", errors) from exc
    return config


class PresetService:
    def __init__(self, session: Session):
        self.session = session
        self.repo = PresetRepository(session)

    def _get(self, owner: User, preset_id: uuid.UUID) -> MenuPreset:
        preset = self.repo.get(preset_id, owner.id)
        if preset is None:
            raise NotFoundError("Preset not found")
        return preset

    def get(self, owner: User, preset_id: uuid.UUID) -> MenuPreset:
        return self._get(owner, preset_id)

    def list(self, owner: User, limit: int, offset: int) -> tuple[list[MenuPreset], int]:
        return self.repo.list(owner.id, limit, offset)

    def create(self, owner: User, name: str, config: dict[str, Any]) -> MenuPreset:
        check_config(config)
        if self.repo.list(owner.id, limit=1)[1] >= MAX_PRESETS_PER_USER:
            raise ConflictError(f"You can save at most {MAX_PRESETS_PER_USER} presets")
        return self._commit(MenuPreset(owner_id=owner.id, name=name, config=config))

    def update(
        self, owner: User, preset_id: uuid.UUID, name: str, config: dict[str, Any]
    ) -> MenuPreset:
        preset = self._get(owner, preset_id)
        preset.name, preset.config = name, check_config(config)
        return self._commit(preset)

    def delete(self, owner: User, preset_id: uuid.UUID) -> None:
        self.repo.delete(self._get(owner, preset_id))
        self.session.commit()

    def _commit(self, preset: MenuPreset) -> MenuPreset:
        try:
            self.repo.add(preset)  # flushes: the unique name is enforced here or at commit
            self.session.commit()
        except IntegrityError as exc:  # uq_menu_presets_owner_name
            self.session.rollback()
            raise ConflictError("You already have a preset with this name") from exc
        record_event(
            self.session, preset.owner_id, "preset_save", details={"preset_id": str(preset.id)}
        )
        self.session.commit()
        self.session.refresh(preset)
        return preset
