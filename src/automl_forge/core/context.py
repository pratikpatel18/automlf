"""Shared agent contracts (AGENTS.md §0)."""

from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal


@dataclass
class AuditEntry:
    stage: str
    action: str
    column: str | None
    decided_by: Literal["user", "auto", "system"]
    reason: str
    params: dict[str, Any] = field(default_factory=dict)
    rows_affected: int | None = None


@dataclass
class ArtifactRef:
    kind: str
    name: str
    local_path: str
    content_type: str


@dataclass
class AgentResult:
    status: Literal["succeeded", "failed", "skipped"]
    outputs: dict[str, Any] = field(default_factory=dict)
    artifacts: list[ArtifactRef] = field(default_factory=list)
    audit: list[AuditEntry] = field(default_factory=list)
    metrics: dict[str, float] = field(default_factory=dict)
    message: str = ""


@dataclass
class JobContext:
    job_id: str
    config: Any  # the validated JobConfig (Phase 10)
    seed: int
    workdir: Path
    logger: Any
    cancel_check: Callable[[], None] = lambda: None
