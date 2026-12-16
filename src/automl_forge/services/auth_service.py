import ipaddress
from datetime import UTC, datetime, timedelta

from sqlalchemy import select, update
from sqlalchemy.orm import Session

from automl_forge.api.schemas.auth import TokenPair
from automl_forge.api.security import (
    DUMMY_HASH,
    create_access_token,
    hash_password,
    hash_token,
    new_refresh_token,
    verify_password,
)
from automl_forge.common.config import Settings
from automl_forge.common.errors import ConflictError, UnauthorizedError, ValidationFailed
from automl_forge.db.models import AuditEvent, RefreshToken, User
from automl_forge.services.common_passwords import COMMON_PASSWORDS

MAX_FAILED_LOGINS = 5
LOCK_MINUTES = 15
MIN_PASSWORD_LEN = 10
MAX_PASSWORD_BYTES = 72  # bcrypt ignores everything after 72 bytes


def check_password(password: str, email: str = "") -> None:
    problems = []
    if len(password) < MIN_PASSWORD_LEN:
        problems.append(f"must be at least {MIN_PASSWORD_LEN} characters")
    if len(password.encode()) > MAX_PASSWORD_BYTES:
        problems.append(f"must be at most {MAX_PASSWORD_BYTES} bytes")
    if password.lower() in COMMON_PASSWORDS or password.lower() == email.lower():
        problems.append("is too common")
    if problems:
        raise ValidationFailed(
            "Password does not meet the policy",
            [{"field": "password", "message": p} for p in problems],
        )


def _ip(value: str | None) -> str | None:
    try:
        return str(ipaddress.ip_address(value or ""))
    except ValueError:
        return None  # e.g. "testclient"; the INET column only accepts real addresses


class AuthService:
    def __init__(self, session: Session, settings: Settings):
        self.session = session
        self.settings = settings

    def register(self, email: str, password: str, full_name: str | None) -> User:
        email = email.strip()
        check_password(password, email)
        if self.session.scalar(select(User.id).where(User.email == email)):
            raise ConflictError("An account with this email already exists")
        user = User(email=email, password_hash=hash_password(password), full_name=full_name)
        self.session.add(user)
        self.session.commit()
        return user

    def login(self, email: str, password: str, ip: str | None, user_agent: str | None) -> TokenPair:
        now = datetime.now(UTC)
        user = self.session.scalar(select(User).where(User.email == email.strip()))
        # Always run one bcrypt check so timing doesn't reveal unknown emails.
        ok = verify_password(password, user.password_hash if user else DUMMY_HASH)
        locked = bool(user and user.locked_until and user.locked_until > now)

        if user is None or locked or not user.is_active or not ok:
            if user and not locked and user.is_active:
                user.failed_login_count += 1
                if user.failed_login_count >= MAX_FAILED_LOGINS:
                    user.locked_until = now + timedelta(minutes=LOCK_MINUTES)
                    user.failed_login_count = 0
            reason = (
                "unknown_email" if user is None else "locked" if locked
                else "inactive" if not user.is_active else "bad_password"
            )  # fmt: skip
            self._audit(user, "login_failed", ip, user_agent, {"reason": reason})
            self.session.commit()  # persist the counter before raising
            raise UnauthorizedError("Invalid credentials")

        user.failed_login_count = 0
        user.locked_until = None
        self._audit(user, "login_success", ip, user_agent, {})
        pair = self._issue(user)
        self.session.commit()
        return pair

    def refresh(self, raw: str) -> TokenPair:
        now = datetime.now(UTC)
        row = self.session.scalar(
            select(RefreshToken).where(RefreshToken.token_hash == hash_token(raw)).with_for_update()
        )
        if row is None:
            raise UnauthorizedError("Invalid or expired token")
        if row.revoked_at is not None:
            # A rotated token came back: assume it leaked and end every session of this user.
            self.session.execute(
                update(RefreshToken)
                .where(RefreshToken.user_id == row.user_id, RefreshToken.revoked_at.is_(None))
                .values(revoked_at=now)
            )
            self.session.commit()
            raise UnauthorizedError("Invalid or expired token")
        user = self.session.get(User, row.user_id)
        if row.expires_at <= now or user is None or not user.is_active:
            raise UnauthorizedError("Invalid or expired token")
        row.revoked_at = now
        pair = self._issue(user)
        self.session.commit()
        return pair

    def logout(self, user: User, raw: str) -> None:
        row = self.session.scalar(
            select(RefreshToken).where(
                RefreshToken.token_hash == hash_token(raw), RefreshToken.user_id == user.id
            )
        )
        if row is not None and row.revoked_at is None:
            row.revoked_at = datetime.now(UTC)
            self.session.commit()

    def _issue(self, user: User) -> TokenPair:
        raw, digest = new_refresh_token()
        self.session.add(
            RefreshToken(
                user_id=user.id,
                token_hash=digest,
                expires_at=datetime.now(UTC) + timedelta(days=self.settings.refresh_token_days),
            )
        )
        return TokenPair(
            access_token=create_access_token(user.id, self.settings),
            refresh_token=raw,
            expires_in=self.settings.access_token_minutes * 60,
        )

    def _audit(
        self, user: User | None, event: str, ip: str | None, user_agent: str | None, details: dict
    ) -> None:
        self.session.add(
            AuditEvent(
                user_id=user.id if user else None,
                event=event,
                ip=_ip(ip),
                user_agent=(user_agent or "")[:500] or None,
                details=details,
            )
        )
