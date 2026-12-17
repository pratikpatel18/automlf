"""Shared agent contracts (AGENTS.md §0). AgentResult and JobContext come with Phase 7."""

from dataclasses import dataclass, field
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
