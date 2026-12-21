
"""Data access layer for mailbox management."""

from datetime import datetime, timedelta, timezone

from bson import ObjectId
from bson.errors import InvalidId

from api.controllers.calendar.services import recompute_conflicts

from api.controllers.mail import bodies
from api.controllers.mail.queries import folder_query
from api.controllers.assistant.vector_store import delete_chunks

from database.db import (
    deleted_messages_col,
    email_attachments_col,
    email_metadata_col,
    mailboxes_col,
    meetings_col,
)


# --------------------------------------------------
# Find Mailbox by ID
# --------------------------------------------------

def find_mailbox_by_id(
    user_id: str,
    mailbox_id: str,
) -> dict | None:

    try:
        # Convert mailbox ID to MongoDB ObjectId
        mailbox_oid = ObjectId(mailbox_id)

        # Find mailbox belonging to the user
        mailbox = mailboxes_col().find_one({
            "_id": mailbox_oid,
            "user_id": user_id,
        })

        return mailbox

    except (InvalidId, TypeError):
        return None


# --------------------------------------------------
# Find Default Mailbox
# --------------------------------------------------

def find_default_mailbox(user_id: str) -> dict | None:

    # Find the user's oldest mailbox
    mailbox = mailboxes_col().find_one(
        {"user_id": user_id},
        sort=[("created_at", 1)],
    )

    return mailbox


# --------------------------------------------------
# Find Mailbox by Email Address
# --------------------------------------------------

def find_mailbox_by_email(
    user_id: str,
    email: str,
) -> dict | None:

    # Search mailbox using user ID and email
    query = {
        "user_id": user_id,
        "email": email,
    }

    return mailboxes_col().find_one(query)


# --------------------------------------------------
# Reset Stuck Synchronizations
# --------------------------------------------------

def reset_stuck_syncs(user_id: str) -> None:

    # Sync processes older than 5 minutes are considered stuck
    cutoff = datetime.now(timezone.utc) - timedelta(minutes=5)

    # Find stuck synchronization processes
    query = {
        "user_id": user_id,
        "sync_status": "syncing",
        "$or": [
            {"sync_started_at": None},
            {"sync_started_at": {"$lte": cutoff}},
        ],
    }

    # Reset their synchronization status
    updates = {
        "$set": {
            "sync_status": "synced",
            "sync_started_at": None,
        }
    }

    mailboxes_col().update_many(
        query,
        updates,
    )


# --------------------------------------------------
# List User Mailboxes
# --------------------------------------------------

def list_user_mailboxes(user_id: str) -> list[dict]:

    # Find all mailboxes belonging to the user
    query = {
        "user_id": user_id
    }

    # Sort newest mailboxes first
    mailboxes = mailboxes_col().find(query).sort(
        "created_at",
        -1,
    )

    return list(mailboxes)


# --------------------------------------------------
# Insert Mailbox
# --------------------------------------------------

def insert_mailbox(doc: dict):

    # Insert mailbox into MongoDB
    result = mailboxes_col().insert_one(doc)

    # Return generated MongoDB ObjectId
    return result.inserted_id


# --------------------------------------------------
# Update Mailbox Fields
# --------------------------------------------------

def update_mailbox_fields(
    mailbox_oid,
    fields: dict,
) -> None:

    # Find mailbox by ObjectId
    query = {
        "_id": mailbox_oid
    }

    # Update only the provided fields
    updates = {
        "$set": fields
    }

    mailboxes_col().update_one(
        query,
        updates,
    )


# --------------------------------------------------
# Delete Mailbox and Related Data
# --------------------------------------------------

def delete_mailbox_cascade(
    user_id: str,
    mailbox_doc: dict,
) -> None:

    # Step 1: Get mailbox ID
    mailbox_id = str(
        mailbox_doc["_id"]
    )

    # Step 2: Define mailbox scope
    scope = {
        "user_id": user_id,
        "mailbox_id": mailbox_id,
    }

    # Step 3: Find all email IDs belonging to this mailbox
    email_ids = email_metadata_col().distinct(
        "_id",
        scope,
    )

    # Step 4: Delete related meetings
    meetings_query = {
        "user_id": user_id,
        "$or": [
            {"mailbox_id": mailbox_id},
            {"email_id": {"$in": email_ids}},
        ],
    }

    meetings_col().delete_many(
        meetings_query
    )

    # Step 5: Delete mailbox email metadata
    email_metadata_col().delete_many(
        scope
    )

    # Step 6: Delete email attachments
    attachments_query = {
        "email_id": {
            "$in": email_ids
        }
    }

    email_attachments_col().delete_many(
        attachments_query
    )

    # Step 7: Delete stored email bodies
    bodies.delete_for_scope(
        user_id,
        mailbox_id,
    )

    # Step 8: Delete previously deleted-message records
    deleted_messages_col().delete_many(
        scope
    )

    # Step 9: Delete mailbox vector embeddings
    delete_chunks(
        user_id,
        mailbox_id=mailbox_id,
    )

    # Step 10: Delete mailbox document
    mailbox_query = {
        "_id": mailbox_doc["_id"]
    }

    mailboxes_col().delete_one(
        mailbox_query
    )

    # Step 11: Recalculate calendar conflicts
    recompute_conflicts(
        user_id
    )


# --------------------------------------------------
# Get Mailbox Email Statistics
# --------------------------------------------------

def mailbox_email_stats(
    user_id: str,
    mailbox_id: str,
) -> tuple[int, int]:

    # Step 1: Build inbox query
    inbox = folder_query(
        user_id,
        "inbox",
        mailbox_id,
    )

    # Step 2: Count all inbox emails
    total = email_metadata_col().count_documents(
        inbox
    )

    # Step 3: Count unread inbox emails
    unread_query = {
        "$and": [
            inbox,
            {"read": False},
        ]
    }

    unread = email_metadata_col().count_documents(
        unread_query
    )

    # Step 4: Return total and unread counts
    return total, unread
