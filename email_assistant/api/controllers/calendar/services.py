"""Calendar meetings: manual events and events promoted from detected email meetings."""

import uuid
from datetime import datetime, timedelta, timezone

from database.db import meetings_col


def _parse_dt(value) -> datetime | None:
    if isinstance(value, datetime):
        parsed = value
    else:
        try:
            parsed = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
        except (TypeError, ValueError):
            return None
    return parsed if parsed.tzinfo else parsed.replace(tzinfo=timezone.utc)


def _clean_mailbox_id(value) -> str | None:
    return str(value).strip() or None if value else None


def _clean_link(value) -> str | None:
    return str(value).strip()[:2000] or None if value else None


def serialize_meeting(doc: dict) -> dict:
    return {
        "id": str(doc["_id"]),
        "title": doc.get("title", ""),
        "start": doc["start"].isoformat(),
        "end": doc["end"].isoformat(),
        "location": doc.get("location"),
        "meeting_link": doc.get("meeting_link"),
        "attendees": doc.get("attendees") or [],
        "notes": doc.get("notes") or "",
        "source": doc.get("source", "manual"),
        "email_id": doc.get("email_id"),
        "mailbox_id": doc.get("mailbox_id"),
        "conflict": bool(doc.get("conflict")),
    }


def recompute_conflicts(user_id: str) -> None:
    """Flag every meeting that overlaps another one."""
    meetings = list(meetings_col().find({"user_id": user_id}, {"start": 1, "end": 1}).sort("start", 1))
    conflicting: set = set()
    for i, current in enumerate(meetings):
        for other in meetings[i + 1:]:
            if other["start"] >= current["end"]:
                break
            conflicting.update((current["_id"], other["_id"]))
    meetings_col().update_many({"user_id": user_id, "_id": {"$in": list(conflicting)}}, {"$set": {"conflict": True}})
    meetings_col().update_many({"user_id": user_id, "_id": {"$nin": list(conflicting)}}, {"$set": {"conflict": False}})


def list_meetings(user_id: str, start_date: str | None, end_date: str | None, mailbox_id: str | None = None) -> list[dict]:
    query: dict = {"user_id": user_id}
    window_start = _parse_dt(start_date) if start_date else None
    window_end = _parse_dt(end_date) if end_date else None
    if window_start and not window_end:
        window_end = window_start + timedelta(days=1)
    if window_start and window_end:
        query["start"] = {"$lt": window_end}
        query["end"] = {"$gt": window_start}
    if mailbox_id:
        query["mailbox_id"] = mailbox_id
    return [serialize_meeting(doc) for doc in meetings_col().find(query).sort("start", 1)]


def _overlapping_titles(user_id: str, start: datetime, end: datetime, exclude_id: str | None = None) -> list[str]:
    query = {"user_id": user_id, "start": {"$lt": end}, "end": {"$gt": start}}
    if exclude_id:
        query["_id"] = {"$ne": exclude_id}
    return [doc.get("title", "Meeting") for doc in meetings_col().find(query, {"title": 1})]


def create_meeting(user_id: str, data: dict) -> tuple[dict | None, list[str]]:
    start, end = _parse_dt(data.get("start")), _parse_dt(data.get("end"))
    if not start or not end or end <= start:
        return None, []
    overlaps = _overlapping_titles(user_id, start, end)
    doc = {
        "_id": str(uuid.uuid4()),
        "user_id": user_id,
        "title": (data.get("title") or "").strip()[:500] or "Meeting",
        "start": start,
        "end": end,
        "location": data.get("location") or None,
        "meeting_link": _clean_link(data.get("meeting_link")),
        "attendees": [str(a).strip() for a in data.get("attendees") or [] if str(a).strip()][:100],
        "notes": (data.get("notes") or "")[:4000],
        "source": "manual",
        "email_id": None,
        "mailbox_id": _clean_mailbox_id(data.get("mailbox_id")),
        "conflict": False,
        "created_at": datetime.now(timezone.utc),
    }
    meetings_col().insert_one(doc)
    recompute_conflicts(user_id)
    return serialize_meeting(meetings_col().find_one({"_id": doc["_id"]})), overlaps


def update_meeting(user_id: str, meeting_id: str, data: dict) -> tuple[dict | None, str | None]:
    """Returns (meeting, None) or (None, error message)."""
    existing = meetings_col().find_one({"_id": meeting_id, "user_id": user_id})
    if not existing:
        return None, "Meeting not found"
    updates: dict = {}
    if "title" in data:
        updates["title"] = (data.get("title") or "").strip()[:500] or "Meeting"
    if "location" in data:
        updates["location"] = data.get("location") or None
    if "meeting_link" in data:
        updates["meeting_link"] = _clean_link(data.get("meeting_link"))
    if isinstance(data.get("attendees"), list):
        updates["attendees"] = [str(a).strip() for a in data["attendees"] if str(a).strip()][:100]
    if "notes" in data:
        updates["notes"] = (data.get("notes") or "")[:4000]
    if "mailbox_id" in data:
        updates["mailbox_id"] = _clean_mailbox_id(data.get("mailbox_id"))
    if "start" in data or "end" in data:
        start = _parse_dt(data["start"]) if "start" in data else existing["start"]
        end = _parse_dt(data["end"]) if "end" in data else existing["end"]
        if not start or not end or end <= start:
            return None, "Invalid start/end times"
        updates.update(start=start, end=end)
    if updates:
        meetings_col().update_one({"_id": meeting_id}, {"$set": updates})
        recompute_conflicts(user_id)
    return serialize_meeting(meetings_col().find_one({"_id": meeting_id})), None


def delete_meeting(user_id: str, meeting_id: str) -> bool:
    if not meetings_col().delete_one({"_id": meeting_id, "user_id": user_id}).deleted_count:
        return False
    recompute_conflicts(user_id)
    return True


def upsert_meeting_from_email(user_id: str, email_id: str, mailbox_id: str, details: dict) -> dict | None:
    """Create or update the calendar event linked to an email's detected meeting."""
    start, end = _parse_dt(details.get("start")), _parse_dt(details.get("end"))
    if not start or not end or end <= start:
        return None
    fields = {
        "title": (details.get("title") or "Meeting")[:500],
        "start": start,
        "end": end,
        "location": details.get("location"),
        "attendees": details.get("attendees") or [],
        "source": "email",
        "mailbox_id": mailbox_id,
    }
    existing = meetings_col().find_one({"user_id": user_id, "email_id": email_id})
    if existing:
        meeting_id = existing["_id"]
        meetings_col().update_one({"_id": meeting_id}, {"$set": fields})
    else:
        meeting_id = str(uuid.uuid4())
        meetings_col().insert_one({
            **fields, "_id": meeting_id, "user_id": user_id, "email_id": email_id,
            "notes": "", "meeting_link": None, "conflict": False, "created_at": datetime.now(timezone.utc),
        })
    recompute_conflicts(user_id)
    return serialize_meeting(meetings_col().find_one({"_id": meeting_id}))


def today_meeting_stats(user_id: str, mailbox_id: str | None = None) -> dict:
    """Meetings today that have not ended yet (for the dashboard briefing)."""
    now = datetime.now(timezone.utc)
    start_of_day = now.replace(hour=0, minute=0, second=0, microsecond=0)
    query: dict = {"user_id": user_id, "start": {"$lt": start_of_day + timedelta(days=1)}, "end": {"$gt": now}}
    if mailbox_id:
        query["mailbox_id"] = mailbox_id
    remaining = list(meetings_col().find(query).sort("start", 1))
    return {
        "meetings_today_count": len(remaining),
        "meetings_today_conflicts": sum(1 for m in remaining if m.get("conflict")),
        "next_meeting": serialize_meeting(remaining[0]) if remaining else None,
    }
