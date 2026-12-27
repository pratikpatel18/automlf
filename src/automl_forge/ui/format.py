"""Small text helpers for the pages."""

from datetime import UTC, datetime


def duration_text(seconds: float | None) -> str:
    if seconds is None:
        return "-"
    if seconds < 10:
        return f"{seconds:.1f} s"
    m, s = divmod(int(round(seconds)), 60)
    return f"{m} min {s} s" if m else f"{s} s"


def score_text(score: float | None) -> str:
    """0.8519 for a ratio; 28,999 for an error in the target's own unit."""
    if score is None:
        return "-"
    return f"{score:,.0f}" if abs(score) >= 1000 else f"{score:.4f}"


def ago(iso: str) -> str:
    """How long ago, because the server's clock time would be wrong in most time zones."""
    minutes = int((datetime.now(UTC) - datetime.fromisoformat(iso)).total_seconds() // 60)
    if minutes < 1:
        return "just now"
    if minutes < 60:
        return f"{minutes} min ago"
    if minutes < 48 * 60:
        return f"{minutes // 60} h ago"
    if minutes < 14 * 24 * 60:
        return f"{minutes // (24 * 60)} days ago"
    return f"{datetime.fromisoformat(iso):%d %b %Y}"


def expired(expires_at: str) -> bool:
    return datetime.fromisoformat(expires_at) <= datetime.now(UTC)
