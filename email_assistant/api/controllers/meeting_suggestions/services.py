"""Meetings the AI spotted in an email, waiting for the user to accept or dismiss them."""

from api.controllers.calendar.services import upsert_meeting_from_email
from api.emails.queries import folder_clauses
from api.emails.serialization import LIST_PROJECTION, serialize_email
from api.emails.store import find_email
from database.db import email_metadata_col

STATUSES = ("pending", "added", "dismissed")


def list_emails_with_meetings(user_id: str, mailbox_id: str | None = None,
                              status: str | None = None) -> dict:
    col = email_metadata_col()
    base = [*folder_clauses(user_id, "inbox", mailbox_id), {"detected_meeting": {"$ne": None}}]
    counts = {name: col.count_documents({"$and": [*base, {"meeting_status": name}]}) for name in STATUSES}
    query = {"$and": base + ([{"meeting_status": status}] if status in counts else [])}
    docs = col.find(query, dict(LIST_PROJECTION)).sort("date", -1).limit(200)
    return {"emails": [serialize_email(doc) for doc in docs], "total": sum(counts.values()), **counts}


def add_to_calendar(user_id: str, email_id: str) -> dict | None:
    """Promote a detected meeting into a real calendar event."""
    from api.controllers.inbox.services import get_email

    doc = find_email(user_id, email_id)
    if not doc or not isinstance(doc.get("detected_meeting"), dict):
        return None
    detected = doc["detected_meeting"]
    meeting = upsert_meeting_from_email(user_id, email_id, doc["mailbox_id"], {
        **detected, "title": detected.get("title") or doc.get("subject") or "Meeting",
    })
    if not meeting:
        return None
    email_metadata_col().update_one(
        {"_id": email_id}, {"$set": {"meeting_status": "added", "meeting_id": meeting["id"]}},
    )
    return {"meeting": meeting, "email": get_email(user_id, email_id)}


def dismiss(user_id: str, email_id: str) -> dict | None:
    from api.controllers.inbox.services import get_email

    result = email_metadata_col().update_one(
        {"_id": email_id, "user_id": user_id, "detected_meeting": {"$ne": None}},
        {"$set": {"meeting_status": "dismissed"}},
    )
    return get_email(user_id, email_id) if result.matched_count else None
