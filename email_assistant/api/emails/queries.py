"""MongoDB query builders for the virtual email folders.

Shared by every controller that lists, counts or filters email.

Every email has exactly one `state`. Starring and snoozing are orthogonal to it:
a trashed email can still be starred. Keeping the state in a single indexed field
(rather than several overlapping booleans) is what lets folder listings be served
straight from an index.
"""

from datetime import datetime, timezone

INBOX = "inbox"
SENT = "sent"
ARCHIVED = "archived"
TRASHED = "trashed"
SPAM = "spam"
STATES = (INBOX, SENT, ARCHIVED, TRASHED, SPAM)

# Folder names used by the clients (they predate `state`, so "trash" maps to "trashed").
FOLDERS = ("inbox", "sent", "trash", "spam", "archive", "star", "snoozed")
_FOLDER_STATE = {"inbox": INBOX, "sent": SENT, "trash": TRASHED, "spam": SPAM, "archive": ARCHIVED}


def not_snoozed(now: datetime) -> dict:
    return {"$or": [{"snoozed_until": None}, {"snoozed_until": {"$lte": now}}]}


def _folder_clauses(folder: str, now: datetime) -> list[dict]:
    if folder == "star":
        return [{"starred": True}, {"state": {"$nin": [TRASHED, SPAM]}}]
    if folder == "snoozed":
        return [{"state": INBOX}, {"snoozed_until": {"$gt": now}}]
    state = _FOLDER_STATE.get(folder, INBOX)
    if state == INBOX:
        return [{"state": INBOX}, not_snoozed(now)]
    return [{"state": state}]


def folder_clauses(user_id: str, folder: str | None = "inbox", mailbox_id: str | None = None,
                   now: datetime | None = None) -> list[dict]:
    """Clauses selecting one virtual folder. Add further filters and wrap in `{"$and": [...]}`."""
    now = now or datetime.now(timezone.utc)
    clauses: list[dict] = [{"user_id": user_id}]
    if mailbox_id:
        clauses.append({"mailbox_id": mailbox_id})
    return clauses + _folder_clauses(folder if folder in FOLDERS else INBOX, now)


def folder_query(user_id: str, folder: str | None = "inbox", mailbox_id: str | None = None,
                 now: datetime | None = None) -> dict:
    return {"$and": folder_clauses(user_id, folder, mailbox_id, now)}


def scope(user_id: str, mailbox_id: str | None = None) -> dict:
    """Every email of a user, or of one mailbox, regardless of state."""
    query = {"user_id": user_id}
    if mailbox_id:
        query["mailbox_id"] = mailbox_id
    return query


def received(user_id: str, mailbox_id: str | None = None) -> dict:
    """Emails that arrived, i.e. excluding the user's own sent mail."""
    return {**scope(user_id, mailbox_id), "state": {"$ne": SENT}}


def start_of_utc_day(now: datetime) -> datetime:
    return now.astimezone(timezone.utc).replace(hour=0, minute=0, second=0, microsecond=0)


def received_since(start: datetime) -> dict:
    """Emails whose own arrival (not a later thread reply) is at or after `start`."""
    return {"$or": [
        {"original_date": {"$gte": start}},
        {"original_date": None, "date": {"$gte": start}},
    ]}
