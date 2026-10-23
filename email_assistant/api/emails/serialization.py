"""Turning stored email documents into the dictionaries the API returns.

Shared by every controller that returns email: the inbox, search, the assistant
and the meeting suggestions.
"""

from datetime import datetime

from . import bodies
from .queries import ARCHIVED, INBOX, SENT, SPAM, TRASHED

# Fields too large to include in list responses (HTML bodies live in `email_bodies`).
LIST_PROJECTION = {"body_text": 0, "attachment_text": 0, "thread_replies": 0, "sent_replies": 0}


def iso(value):
    return value.isoformat() if isinstance(value, datetime) else value


def serialize_detected_meeting(meeting: dict | None) -> dict | None:
    if not isinstance(meeting, dict) or not meeting.get("start") or not meeting.get("end"):
        return None
    return {
        "title": meeting.get("title") or "Meeting",
        "start": iso(meeting["start"]),
        "end": iso(meeting["end"]),
        "location": meeting.get("location"),
        "attendees": meeting.get("attendees") or [],
    }


def serialize_email(doc: dict) -> dict:
    state = doc.get("state") or INBOX
    thread_count = doc.get("thread_count")
    if thread_count is None:
        thread_count = 1 + len(doc.get("thread_replies") or []) + len(doc.get("sent_replies") or [])
    return {
        "id": str(doc["_id"]),
        "mailbox_id": doc.get("mailbox_id", ""),
        "subject": doc.get("subject", ""),
        "from_name": doc.get("from_name", ""),
        "from_email": doc.get("from_email", ""),
        "to": doc.get("to") if isinstance(doc.get("to"), list) else [],
        "cc": doc.get("cc") or [],
        "date": doc.get("date"),
        "original_date": iso(doc.get("original_date")),
        "preview": doc.get("preview", ""),
        "read": bool(doc.get("read")),
        "starred": bool(doc.get("starred")),
        "labels": doc.get("labels") or [],
        "has_attachment": bool(doc.get("has_attachment")),
        "attachments": doc.get("attachments") if isinstance(doc.get("attachments"), list) else [],
        "priority": doc.get("priority") or "medium",
        "ai_summary": doc.get("ai_summary"),
        "sentiment_score": doc.get("sentiment_score"),
        "snoozed_until": doc.get("snoozed_until"),
        "replied_at": iso(doc.get("replied_at")),
        "thread_count": thread_count,
        # `state` is authoritative; the booleans are kept for older clients.
        "state": state,
        "is_sent": state == SENT,
        "archived": state == ARCHIVED,
        "trashed": state == TRASHED,
        "spam": state == SPAM,
        "detected_meeting": serialize_detected_meeting(doc.get("detected_meeting")),
        "meeting_status": doc.get("meeting_status"),
    }


def serialize_email_detail(doc: dict) -> dict:
    """Full email, with the HTML bodies loaded from `email_bodies` and merged back in."""
    html_by_message = bodies.html_by_message(doc["_id"])
    own_html = html_by_message.get(doc.get("message_id")) or ""
    replies = [
        {**reply, "body_html": html_by_message.get(reply.get("message_id")) or reply.get("body_html") or ""}
        for reply in doc.get("thread_replies") or []
    ]
    return {
        **serialize_email(doc),
        "body": own_html or doc.get("body_text") or "",
        "body_is_html": bool(own_html),
        "thread_id": doc.get("thread_id"),
        "total_chunks": 1,
        "thread_replies": replies,
        "sent_replies": doc.get("sent_replies") or [],
    }
