"""Keep local read/star authoritative only while an outbound IMAP sync is pending."""

from __future__ import annotations

from datetime import datetime, timezone

# After this many seconds, accept inbound IMAP flags even if outbound is stuck.
PENDING_MAX_SECONDS = 180


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


def _parse_dt(value) -> datetime | None:
    if not value:
        return None
    if isinstance(value, datetime):
        dt = value
    else:
        try:
            dt = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
        except (ValueError, TypeError):
            return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def stamp_local_flag_fields(fields: dict) -> dict:
    """Tag documents when read/starred change via our API (outbound IMAP may lag)."""
    out = dict(fields)
    if "read" in fields or "starred" in fields:
        out["local_flags_at"] = utcnow()
        out["flags_outbound_pending"] = True
    return out


def _outbound_still_pending(existing: dict) -> bool:
    """True only while we are still pushing a local flag change to IMAP."""
    if not existing.get("flags_outbound_pending"):
        local_at = _parse_dt(existing.get("local_flags_at"))
        if not local_at:
            return False
        synced_at = _parse_dt(existing.get("imap_flags_synced_at"))
        if synced_at is not None and synced_at >= local_at:
            return False
        age = (utcnow() - local_at).total_seconds()
        return age < PENDING_MAX_SECONDS

    local_at = _parse_dt(existing.get("local_flags_at"))
    if not local_at:
        return True
    age = (utcnow() - local_at).total_seconds()
    return age < PENDING_MAX_SECONDS


def imap_should_skip_read(existing: dict) -> bool:
    """Thread parents keep local read logic; block inbound only during outbound pending."""
    if existing.get("thread_replies"):
        return True
    return _outbound_still_pending(existing)


def imap_should_skip_starred(existing: dict) -> bool:
    return _outbound_still_pending(existing)


def merge_imap_read_starred(existing: dict, is_read: bool, is_starred: bool) -> dict:
    """Apply inbound IMAP FLAGS when not blocked by a pending outbound sync."""
    updates: dict = {}
    if not existing.get("thread_replies"):
        if existing.get("read") != is_read and not imap_should_skip_read(existing):
            updates["read"] = is_read
            updates["flags_outbound_pending"] = False
    if existing.get("starred") != is_starred and not imap_should_skip_starred(existing):
        updates["starred"] = is_starred
        updates["flags_outbound_pending"] = False
    return updates


def confirm_imap_flags_synced(user_id: str, email_ids: list[str]) -> None:
    if not email_ids:
        return
    from database.db import email_metadata_col

    email_metadata_col().update_many(
        {"_id": {"$in": email_ids}, "user_id": user_id},
        {
            "$set": {
                "imap_flags_synced_at": utcnow(),
                "flags_outbound_pending": False,
            }
        },
    )
