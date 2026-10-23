"""Organising email: read/star flags, labels, folder moves, snoozing and deletion.

The underlying primitives live in `api.emails.store`; this layer adds the behaviour
that is specific to acting on a selection of emails.
"""

from api.emails.queries import folder_clauses
from api.emails.store import (
    delete_all_emails,
    delete_emails,
    move_emails,
    snooze_emails,
    update_emails,
)
from api.mail.threads import THREAD_SUMMARY_FIELDS
from database.db import email_metadata_col

from api.emails.store import find_email  # noqa: F401  (re-exported for the view)

__all__ = [
    "delete_all_emails", "delete_emails", "move_emails", "snooze_emails", "update_emails",
    "mark_all", "delete_thread_message",
]


def mark_all(user_id: str, read: bool, mailbox_id: str | None = None) -> dict:
    """Mark the whole inbox read or unread."""
    query = {"$and": [*folder_clauses(user_id, "inbox", mailbox_id), {"read": not read}]}
    email_ids = [doc["_id"] for doc in email_metadata_col().find(query, {"_id": 1})]
    result = update_emails(user_id, email_ids, {"read": read}) if email_ids else {"processed": 0}
    return {"marked": result["processed"], "failed": 0}


def delete_thread_message(user_id: str, email_id: str, kind: str, index: int) -> dict | None:
    """Remove one embedded reply (`kind` is "thread_replies" or "sent_replies")."""
    from api.controllers.inbox.services import get_email

    doc = find_email(user_id, email_id)
    replies = list((doc or {}).get(kind) or [])
    if not doc or not 0 <= index < len(replies):
        return None
    replies.pop(index)
    email_metadata_col().update_one(
        {"_id": email_id}, {"$set": {kind: replies}, "$unset": THREAD_SUMMARY_FIELDS},
    )
    return get_email(user_id, email_id)
