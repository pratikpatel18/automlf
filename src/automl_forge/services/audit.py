import ipaddress
import uuid
from typing import Any

from sqlalchemy.orm import Session

from automl_forge.db.models import AuditEvent


def _ip(value: str | None) -> str | None:
    try:
        return str(ipaddress.ip_address(value or ""))
    except ValueError:
        return None  # e.g. "testclient"; the INET column only accepts real addresses


def record_event(
    session: Session,
    user_id: uuid.UUID | None,
    event: str,
    ip: str | None = None,
    user_agent: str | None = None,
    details: dict[str, Any] | None = None,
) -> None:
    """Security audit trail (DATABASE.md §2.13). The caller commits."""
    session.add(
        AuditEvent(
            user_id=user_id,
            event=event,
            ip=_ip(ip),
            user_agent=(user_agent or "")[:500] or None,
            details=details or {},
        )
    )
