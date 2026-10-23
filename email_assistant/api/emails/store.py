"""Reading and changing stored email, with changes mirrored to the mail server.

These are the primitives more than one controller needs: looking an email up, and
changing its flags, folder, snooze or existence. MongoDB is updated first so the UI
responds immediately; the slower IMAP call follows on a worker thread.
"""

import json
from datetime import datetime, timedelta, timezone

from api.mail import imap
from api.utils.background import run_in_background
from api.utils.vector_store import delete_chunks, legacy_email_content
from database.db import deleted_messages_col, email_attachments_col, email_metadata_col, meetings_col

from . import bodies
from .queries import ARCHIVED, INBOX, SENT, SPAM, TRASHED

# How long a local read/star change wins over inbound server flags while it is pushed.
FLAG_PUSH_GRACE = timedelta(minutes=3)

# action -> (new state, IMAP destination folder, IMAP folders to look in)
MOVES = {
    "archive": (ARCHIVED, "archive", ("inbox",)),
    "trash": (TRASHED, "trash", ("inbox", "sent", "archive", "spam")),
    "spam": (SPAM, "spam", ("inbox", "archive")),
    "inbox": (INBOX, "inbox", ("trash", "archive", "spam")),
}


# ── Lookup ───────────────────────────────────────────────────────────────────

def find_email(user_id: str, email_id: str) -> dict | None:
    doc = email_metadata_col().find_one({"_id": email_id, "user_id": user_id})
    if doc and "body_text" not in doc and doc.get("state") != SENT:
        doc = _migrate_legacy_content(doc)
    return doc


def _migrate_legacy_content(doc: dict) -> dict:
    """Emails synced by an earlier version kept their body in Qdrant; move it here."""
    content = legacy_email_content(doc["user_id"], doc["_id"])
    fields = {
        "body_text": content.get("body_text", ""),
        "attachment_text": content.get("attachment_text", ""),
        "has_attachment": content.get("has_attachment", False),
    }
    for key in ("to", "attachments"):
        value = content.get(key)
        if isinstance(value, str):
            try:
                value = json.loads(value)
            except json.JSONDecodeError:
                value = None
        if isinstance(value, list):
            fields[key] = value
    email_metadata_col().update_one({"_id": doc["_id"]}, {"$set": fields})
    bodies.save(doc["_id"], doc["user_id"], doc["mailbox_id"], doc.get("message_id", ""),
                content.get("body_html", ""))
    return {**doc, **fields}


def fetch_for_action(user_id: str, email_ids: list[str]) -> tuple[list[dict], list[str]]:
    """Return (the user's emails among `email_ids`, the ids that were not found)."""
    docs = list(email_metadata_col().find(
        {"_id": {"$in": list(dict.fromkeys(email_ids))}, "user_id": user_id},
        {"mailbox_id": 1, "message_id": 1, "thread_message_ids": 1, "imap_uid": 1,
         "state": 1, "previous_state": 1},
    ))
    found = {doc["_id"] for doc in docs}
    return docs, [email_id for email_id in email_ids if email_id not in found]


# ── Mirroring to IMAP ────────────────────────────────────────────────────────

def _message_ids_by_mailbox(docs: list[dict]) -> dict[str, list[str]]:
    grouped: dict[str, list[str]] = {}
    for doc in docs:
        ids = [doc.get("message_id"), *(doc.get("thread_message_ids") or [])]
        grouped.setdefault(doc["mailbox_id"], []).extend(mid for mid in ids if mid)
    return grouped


def push_to_imap(user_id: str, docs: list[dict], operation, *args) -> None:
    """Run `operation(mailbox, message_ids, *args)` once per mailbox, off the request."""
    from api.controllers.mailboxes.services import find_mailbox

    for mailbox_id, message_ids in _message_ids_by_mailbox(docs).items():
        mailbox = find_mailbox(user_id, mailbox_id)
        if mailbox and message_ids:
            run_in_background(operation, mailbox, message_ids, *args)


def _push_flag(user_id: str, docs: list[dict], flag: bytes, enabled: bool) -> None:
    def push(mailbox, message_ids):
        try:
            imap.set_flag(mailbox, message_ids, flag, enabled)
        finally:
            email_metadata_col().update_many(
                {"_id": {"$in": [doc["_id"] for doc in docs]}},
                {"$set": {"flags_pending_until": None}},
            )

    push_to_imap(user_id, docs, push)


# ── Changes ──────────────────────────────────────────────────────────────────

def update_emails(user_id: str, email_ids: list[str], changes: dict) -> dict:
    """Apply read / starred / labels changes, and push flag changes to the server."""
    docs, failed = fetch_for_action(user_id, email_ids)
    if docs:
        fields = dict(changes)
        if "read" in changes or "starred" in changes:
            fields["flags_pending_until"] = datetime.now(timezone.utc) + FLAG_PUSH_GRACE
        email_metadata_col().update_many({"_id": {"$in": [doc["_id"] for doc in docs]}}, {"$set": fields})
        if "read" in changes:
            _push_flag(user_id, docs, imap.SEEN, changes["read"])
        if "starred" in changes:
            _push_flag(user_id, docs, imap.FLAGGED, changes["starred"])
    return {"processed": len(docs), "failed": failed}


def move_emails(user_id: str, email_ids: list[str], action: str) -> dict:
    """Move emails between folders. Restoring sent mail returns it to Sent."""
    state, destination, sources = MOVES[action]
    docs, failed = fetch_for_action(user_id, email_ids)
    if not docs:
        return {"processed": 0, "failed": failed}

    ids = [doc["_id"] for doc in docs]
    if state == INBOX:
        was_sent = [doc["_id"] for doc in docs if doc.get("previous_state") == SENT]
        if was_sent:
            email_metadata_col().update_many(
                {"_id": {"$in": was_sent}}, {"$set": {"state": SENT, "snoozed_until": None}},
            )
            ids = [email_id for email_id in ids if email_id not in set(was_sent)]
    if ids:
        email_metadata_col().update_many(
            {"_id": {"$in": ids}},
            [{"$set": {"previous_state": "$state", "state": state, "snoozed_until": None}}],
        )
    push_to_imap(user_id, docs, imap.move_messages, destination, sources)
    return {"processed": len(docs), "failed": failed}


def snooze_emails(user_id: str, email_ids: list[str], hours: int) -> dict:
    docs, failed = fetch_for_action(user_id, email_ids)
    until = datetime.now(timezone.utc) + timedelta(hours=hours)
    email_metadata_col().update_many(
        {"_id": {"$in": [doc["_id"] for doc in docs]}}, {"$set": {"snoozed_until": until}},
    )
    return {"processed": len(docs), "failed": failed}


def delete_emails(user_id: str, email_ids: list[str]) -> dict:
    """Remove emails from the app and move them to Trash on the server.

    A tombstone per Message-ID stops the next sync from importing them again.
    """
    from api.controllers.calendar.services import recompute_conflicts

    docs, failed = fetch_for_action(user_id, email_ids)
    if not docs:
        return {"processed": 0, "failed": failed}

    ids = [doc["_id"] for doc in docs]
    now = datetime.now(timezone.utc)
    for doc in docs:
        for message_id in [doc.get("message_id"), *(doc.get("thread_message_ids") or [])]:
            if not message_id:
                continue
            deleted_messages_col().update_one(
                {"user_id": user_id, "mailbox_id": doc["mailbox_id"], "message_id": message_id},
                {"$set": {
                    "imap_uid": doc.get("imap_uid") if message_id == doc.get("message_id") else None,
                    "deleted_at": now,
                }},
                upsert=True,
            )
    push_to_imap(user_id, docs, imap.move_messages, "trash", ("inbox", "sent", "archive", "spam"))

    email_metadata_col().delete_many({"_id": {"$in": ids}})
    email_attachments_col().delete_many({"email_id": {"$in": ids}})
    bodies.delete_for_emails(ids)
    if meetings_col().delete_many({"user_id": user_id, "email_id": {"$in": ids}}).deleted_count:
        recompute_conflicts(user_id)
    delete_chunks(user_id, email_ids=ids)
    return {"processed": len(ids), "failed": failed}


def delete_all_emails(user_id: str) -> dict:
    """Remove every synced email of a user. Mailboxes and settings are untouched."""
    from api.controllers.calendar.services import recompute_conflicts

    deleted = email_metadata_col().delete_many({"user_id": user_id}).deleted_count
    email_attachments_col().delete_many({"user_id": user_id})
    deleted_messages_col().delete_many({"user_id": user_id})
    bodies.delete_for_scope(user_id)
    meetings_col().delete_many({"user_id": user_id, "source": "email"})
    recompute_conflicts(user_id)
    delete_chunks(user_id)
    return {"deleted": deleted}
