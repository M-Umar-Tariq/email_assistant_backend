
"""Store and manage emails in MongoDB.

Changes are saved to MongoDB first so the UI updates immediately.
IMAP operations are then scheduled in background threads.
"""

import json
from datetime import datetime, timedelta, timezone

from api.controllers.mail.background import run_in_background
from api.controllers.mailboxes import imap
from api.controllers.assistant.vector_store import (
    delete_chunks,
    legacy_email_content,
)

from database.db import (
    deleted_messages_col,
    email_attachments_col,
    email_metadata_col,
    meetings_col,
)

from . import bodies
from .queries import ARCHIVED, INBOX, SENT, SPAM, TRASHED


# --------------------------------------------------
# Constants
# --------------------------------------------------

FLAG_PUSH_GRACE = timedelta(minutes=3)

# Action -> (new state, IMAP destination, source folders)
MOVES = {
    "archive": (ARCHIVED, "archive", ("inbox",)),
    "trash": (TRASHED, "trash", ("inbox", "sent", "archive", "spam")),
    "spam": (SPAM, "spam", ("inbox", "archive")),
    "inbox": (INBOX, "inbox", ("trash", "archive", "spam")),
}


# ==================================================
# EMAIL LOOKUP
# ==================================================

def find_email(
    user_id: str,
    email_id: str,
) -> dict | None:

    # Find email belonging to the user
    query = {
        "_id": email_id,
        "user_id": user_id,
    }

    doc = email_metadata_col().find_one(query)

    # Migrate old emails without body_text
    if doc and "body_text" not in doc and doc.get("state") != SENT:
        doc = _migrate_legacy_content(doc)

    return doc


# --------------------------------------------------
# Migrate Legacy Email Content
# --------------------------------------------------

def _migrate_legacy_content(doc: dict) -> dict:
    """Move email content from the legacy vector store into MongoDB."""

    # Retrieve old email content
    content = legacy_email_content(
        doc["user_id"],
        doc["_id"],
    )

    # Prepare email content fields
    fields = {
        "body_text": content.get("body_text", ""),
        "attachment_text": content.get("attachment_text", ""),
        "has_attachment": content.get("has_attachment", False),
    }

    # Restore recipients and attachments
    for key in ("to", "attachments"):

        value = content.get(key)

        # Parse JSON strings when necessary
        if isinstance(value, str):
            try:
                value = json.loads(value)
            except json.JSONDecodeError:
                value = None

        if isinstance(value, list):
            fields[key] = value

    # Update email metadata
    email_metadata_col().update_one(
        {"_id": doc["_id"]},
        {"$set": fields},
    )

    # Save legacy HTML body
    bodies.save(
        doc["_id"],
        doc["user_id"],
        doc["mailbox_id"],
        doc.get("message_id", ""),
        content.get("body_html", ""),
    )

    return {
        **doc,
        **fields,
    }


# --------------------------------------------------
# Find Emails for an Action
# --------------------------------------------------

def fetch_for_action(
    user_id: str,
    email_ids: list[str],
) -> tuple[list[dict], list[str]]:
    """Return accessible emails and IDs that were not found."""

    # Remove duplicate IDs before querying
    unique_ids = list(dict.fromkeys(email_ids))

    query = {
        "_id": {"$in": unique_ids},
        "user_id": user_id,
    }

    projection = {
        "mailbox_id": 1,
        "message_id": 1,
        "thread_message_ids": 1,
        "imap_uid": 1,
        "state": 1,
        "previous_state": 1,
    }

    # Retrieve matching emails
    docs = list(
        email_metadata_col().find(query, projection)
    )

    # Identify IDs that were found
    found = {
        doc["_id"]
        for doc in docs
    }

    # Identify missing or inaccessible IDs
    failed = [
        email_id
        for email_id in email_ids
        if email_id not in found
    ]

    return docs, failed


# ==================================================
# IMAP SYNCHRONIZATION
# ==================================================

def _message_ids_by_mailbox(
    docs: list[dict],
) -> dict[str, list[str]]:
    """Group email and thread message IDs by mailbox."""

    grouped: dict[str, list[str]] = {}

    for doc in docs:

        message_ids = [
            doc.get("message_id"),
            *(doc.get("thread_message_ids") or []),
        ]

        # Include only non-empty message IDs
        valid_ids = [
            message_id
            for message_id in message_ids
            if message_id
        ]

        mailbox_id = doc["mailbox_id"]

        grouped.setdefault(
            mailbox_id,
            [],
        ).extend(valid_ids)

    return grouped


# --------------------------------------------------
# Schedule IMAP Operation
# --------------------------------------------------

def push_to_imap(
    user_id: str,
    docs: list[dict],
    operation,
    *args,
) -> None:
    """Run an IMAP operation in the background for each mailbox."""

    from api.controllers.mailboxes.services import find_mailbox

    # Group message IDs by mailbox
    grouped = _message_ids_by_mailbox(docs)

    for mailbox_id, message_ids in grouped.items():

        mailbox = find_mailbox(
            user_id,
            mailbox_id,
        )

        if mailbox and message_ids:
            run_in_background(
                operation,
                mailbox,
                message_ids,
                *args,
            )


# --------------------------------------------------
# Push Read or Starred Flags
# --------------------------------------------------

def _push_flag(
    user_id: str,
    docs: list[dict],
    flag: bytes,
    enabled: bool,
) -> None:

    # Background IMAP flag operation
    def push(mailbox, message_ids):

        try:
            imap.set_flag(
                mailbox,
                message_ids,
                flag,
                enabled,
            )

        finally:
            # Clear pending flags after IMAP attempt
            email_ids = [
                doc["_id"]
                for doc in docs
            ]

            email_metadata_col().update_many(
                {"_id": {"$in": email_ids}},
                {"$set": {"flags_pending_until": None}},
            )

    push_to_imap(
        user_id,
        docs,
        push,
    )


# ==================================================
# UPDATE EMAILS
# ==================================================

def update_emails(
    user_id: str,
    email_ids: list[str],
    changes: dict,
) -> dict:
    """Update email fields and synchronize read/star flags."""

    # Find emails belonging to the user
    docs, failed = fetch_for_action(
        user_id,
        email_ids,
    )

    if docs:

        # Copy requested changes
        fields = dict(changes)

        # Temporarily protect local flag changes
        if "read" in changes or "starred" in changes:
            fields["flags_pending_until"] = (
                datetime.now(timezone.utc) + FLAG_PUSH_GRACE
            )

        # Update MongoDB first
        ids = [doc["_id"] for doc in docs]

        email_metadata_col().update_many(
            {"_id": {"$in": ids}},
            {"$set": fields},
        )

        # Synchronize read status
        if "read" in changes:
            _push_flag(
                user_id,
                docs,
                imap.SEEN,
                changes["read"],
            )

        # Synchronize starred status
        if "starred" in changes:
            _push_flag(
                user_id,
                docs,
                imap.FLAGGED,
                changes["starred"],
            )

    return {
        "processed": len(docs),
        "failed": failed,
    }


# ==================================================
# MOVE EMAILS
# ==================================================

def move_emails(
    user_id: str,
    email_ids: list[str],
    action: str,
) -> dict:
    """Move emails to another folder and update IMAP."""

    # Get folder movement configuration
    state, destination, sources = MOVES[action]

    # Find emails
    docs, failed = fetch_for_action(
        user_id,
        email_ids,
    )

    if not docs:
        return {
            "processed": 0,
            "failed": failed,
        }

    ids = [doc["_id"] for doc in docs]

    # Restore previously sent emails to Sent
    if state == INBOX:

        was_sent = [
            doc["_id"]
            for doc in docs
            if doc.get("previous_state") == SENT
        ]

        if was_sent:

            email_metadata_col().update_many(
                {"_id": {"$in": was_sent}},
                {
                    "$set": {
                        "state": SENT,
                        "snoozed_until": None,
                    }
                },
            )

            ids = [
                email_id
                for email_id in ids
                if email_id not in set(was_sent)
            ]

    # Update remaining emails
    if ids:
        email_metadata_col().update_many(
            {"_id": {"$in": ids}},
            [
                {
                    "$set": {
                        "previous_state": "$state",
                        "state": state,
                        "snoozed_until": None,
                    }
                }
            ],
        )

    # Schedule server-side folder movement
    push_to_imap(
        user_id,
        docs,
        imap.move_messages,
        destination,
        sources,
    )

    return {
        "processed": len(docs),
        "failed": failed,
    }


# ==================================================
# SNOOZE EMAILS
# ==================================================

def snooze_emails(
    user_id: str,
    email_ids: list[str],
    hours: int,
) -> dict:

    # Find requested emails
    docs, failed = fetch_for_action(
        user_id,
        email_ids,
    )

    # Calculate snooze expiration
    until = (
        datetime.now(timezone.utc)
        + timedelta(hours=hours)
    )

    ids = [doc["_id"] for doc in docs]

    # Update snooze time
    email_metadata_col().update_many(
        {"_id": {"$in": ids}},
        {"$set": {"snoozed_until": until}},
    )

    return {
        "processed": len(docs),
        "failed": failed,
    }


# ==================================================
# DELETE SELECTED EMAILS
# ==================================================

def delete_emails(
    user_id: str,
    email_ids: list[str],
) -> dict:
    """Delete local emails and move server copies to Trash.

    Tombstones prevent deleted messages from being imported again.
    """

    from api.controllers.calendar.services import recompute_conflicts

    # Step 1: Find emails
    docs, failed = fetch_for_action(
        user_id,
        email_ids,
    )

    if not docs:
        return {
            "processed": 0,
            "failed": failed,
        }

    ids = [doc["_id"] for doc in docs]
    now = datetime.now(timezone.utc)

    # Step 2: Create deletion records for each Message-ID
    for doc in docs:

        message_ids = [
            doc.get("message_id"),
            *(doc.get("thread_message_ids") or []),
        ]

        for message_id in message_ids:

            if not message_id:
                continue

            query = {
                "user_id": user_id,
                "mailbox_id": doc["mailbox_id"],
                "message_id": message_id,
            }

            updates = {
                "$set": {
                    "imap_uid": (
                        doc.get("imap_uid")
                        if message_id == doc.get("message_id")
                        else None
                    ),
                    "deleted_at": now,
                }
            }

            deleted_messages_col().update_one(
                query,
                updates,
                upsert=True,
            )

    # Step 3: Schedule movement to IMAP Trash
    push_to_imap(
        user_id,
        docs,
        imap.move_messages,
        "trash",
        ("inbox", "sent", "archive", "spam"),
    )

    # Step 4: Delete email metadata
    email_metadata_col().delete_many({
        "_id": {"$in": ids}
    })

    # Step 5: Delete attachments
    email_attachments_col().delete_many({
        "email_id": {"$in": ids}
    })

    # Step 6: Delete HTML bodies
    bodies.delete_for_emails(ids)

    # Step 7: Delete related calendar meetings
    meetings_result = meetings_col().delete_many({
        "user_id": user_id,
        "email_id": {"$in": ids},
    })

    # Recalculate conflicts only if meetings were deleted
    if meetings_result.deleted_count:
        recompute_conflicts(user_id)

    # Step 8: Delete vector store chunks
    delete_chunks(
        user_id,
        email_ids=ids,
    )

    return {
        "processed": len(ids),
        "failed": failed,
    }


# ==================================================
# DELETE ALL EMAILS
# ==================================================

def delete_all_emails(user_id: str) -> dict:
    """Delete all synced emails while keeping mailboxes and settings."""

    from api.controllers.calendar.services import recompute_conflicts

    # Step 1: Delete email metadata
    deleted = email_metadata_col().delete_many({
        "user_id": user_id
    }).deleted_count

    # Step 2: Delete attachments
    email_attachments_col().delete_many({
        "user_id": user_id
    })

    # Step 3: Delete deletion records
    deleted_messages_col().delete_many({
        "user_id": user_id
    })

    # Step 4: Delete stored HTML bodies
    bodies.delete_for_scope(user_id)

    # Step 5: Delete email-related meetings
    meetings_col().delete_many({
        "user_id": user_id,
        "source": "email",
    })

    # Step 6: Recalculate calendar conflicts
    recompute_conflicts(user_id)

    # Step 7: Delete vector store chunks
    delete_chunks(user_id)

    return {
        "deleted": deleted
    }
