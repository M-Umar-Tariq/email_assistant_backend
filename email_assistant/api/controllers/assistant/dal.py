"""Data access layer for the conversational email assistant."""

import re

from api.controllers.authentication.jwt import find_user
from api.controllers.mail.queries import FOLDERS, folder_clauses, received_in_range
from api.controllers.mail.sender_match import sender_filter_clause

from database.db import (
    email_metadata_col,
    mailboxes_col,
)


# Exclude HTML bodies of thread replies
PROJECTION = {
    "thread_replies.body_html": 0
}


# --------------------------------------------------
# Find User
# --------------------------------------------------

def find_user_by_id(user_id: str) -> dict | None:
    return find_user(user_id)


# --------------------------------------------------
# Find Recent Emails
# --------------------------------------------------

def find_recent_emails(
    user_id: str,
    mailbox_id: str | None,
    plan: dict,
) -> list[dict]:

    # Choose requested folder, or starred / inbox
    requested_folder = plan.get("folder") or "inbox"
    if plan.get("starred"):
        folder = "star"
    elif requested_folder in FOLDERS:
        folder = requested_folder
    else:
        folder = "inbox"

    clauses = folder_clauses(
        user_id,
        folder,
        mailbox_id,
    )

    # Filter by read/unread status
    if plan.get("unread") is not None:
        clauses.append({
            "read": not plan["unread"]
        })

    # Filter emails with attachments
    if plan.get("has_attachment"):
        clauses.append({
            "has_attachment": True
        })

    date_clause = received_in_range(
        plan.get("date_from"),
        plan.get("date_to"),
    )
    if date_clause:
        clauses.append(date_clause)

    senders = plan.get("senders") or []
    if senders:
        sender_clauses = [
            sender_filter_clause(str(token).strip())
            for token in senders
        ]
        sender_clauses = [clause for clause in sender_clauses if clause]
        if sender_clauses:
            clauses.append({"$or": sender_clauses})

    # Build MongoDB query
    query = {
        "$and": clauses
    }

    # Fetch latest matching emails
    cursor = (
        email_metadata_col()
        .find(query, dict(**PROJECTION))
        .sort("date", -1)
    )
    limit = plan.get("limit")
    if limit and limit > 0:
        cursor = cursor.limit(limit)

    return list(cursor)


# --------------------------------------------------
# Keyword Search Fallback
# --------------------------------------------------

def find_keyword_fallback_emails(
    user_id: str,
    mailbox_id: str | None,
    words: list[str],
    limit: int,
    folder: str = "inbox",
) -> list[dict]:

    # Return empty result if no keywords exist
    if not words:
        return []

    # Create case-insensitive search pattern
    pattern = {
        "$regex": "|".join(words),
        "$options": "i",
    }

    # Get folder filtering conditions
    clauses = folder_clauses(
        user_id,
        folder if folder in FOLDERS else "inbox",
        mailbox_id,
    )

    # Search keywords in email fields
    clauses.append({
        "$or": [
            {"subject": pattern},
            {"from_name": pattern},
            {"from_email": pattern},
            {"body_text": pattern},
            {"labels": pattern},
        ]
    })

    query = {
        "$and": clauses
    }

    # Fetch matching emails
    cursor = (
        email_metadata_col()
        .find(query, dict(**PROJECTION))
        .sort("date", -1)
    )
    if limit and limit > 0:
        cursor = cursor.limit(limit)

    return list(cursor)


# --------------------------------------------------
# Find Emails by IDs
# --------------------------------------------------

def find_emails_by_ids(
    user_id: str,
    email_ids: list[str],
) -> list[dict]:

    if not email_ids:
        return []

    # Match email IDs belonging to the user
    query = {
        "_id": {
            "$in": email_ids
        },
        "user_id": user_id,
    }

    emails = email_metadata_col().find(
        query,
        dict(**PROJECTION),
    )

    return list(emails)


# --------------------------------------------------
# Find Emails by Sender Addresses or Names
# --------------------------------------------------

def find_emails_from_addresses(
    user_id: str,
    mailbox_id: str | None,
    addresses: list[str],
    limit: int,
    folder: str = "inbox",
) -> list[dict]:

    if not addresses:
        return []

    # Get folder filtering conditions
    clauses = folder_clauses(
        user_id,
        folder if folder in FOLDERS else "inbox",
        mailbox_id,
    )

    or_conditions = []
    for addr in addresses:
        clause = sender_filter_clause(str(addr).strip())
        if clause:
            or_conditions.append(clause)

    if not or_conditions:
        return []

    clauses.append({"$or": or_conditions})

    query = {
        "$and": clauses
    }

    # Fetch matching emails
    cursor = (
        email_metadata_col()
        .find(query, dict(**PROJECTION))
        .sort("date", -1)
    )
    if limit and limit > 0:
        cursor = cursor.limit(limit)

    return list(cursor)


# --------------------------------------------------
# List User Mailboxes
# --------------------------------------------------

def list_user_mailboxes(user_id: str) -> list[dict]:

    # Find all mailboxes belonging to the user
    mailboxes = mailboxes_col().find({
        "user_id": user_id
    })

    # Format mailbox information
    results = []

    for mailbox in mailboxes:
        results.append({
            "id": str(mailbox["_id"]),
            "email": mailbox["email"],
            "name": mailbox.get("name", ""),
            "sync_status": mailbox.get("sync_status", "pending"),
            "last_sync_at": str(mailbox.get("last_sync_at") or ""),
        })

    return results



"""Data access layer for assistant actions."""

from api.controllers.mail import store
from api.controllers.mail.queries import folder_clauses
from database.db import email_metadata_col


# --------------------------------------------------
# Check Existing Email IDs
# --------------------------------------------------

def existing_ids(
    user_id: str,
    ids: list[str],
) -> list[str]:

    # Find emails belonging to the user
    query = {
        "_id": {"$in": ids},
        "user_id": user_id,
    }

    emails = email_metadata_col().find(
        query,
        {"_id": 1},
    )

    # Collect existing email IDs
    found = set()

    for email in emails:
        found.add(email["_id"])

    # Preserve the original ID order
    existing = []

    for email_id in ids:
        if email_id in found:
            existing.append(email_id)

    return existing


# --------------------------------------------------
# Find Email IDs Using Filters
# --------------------------------------------------

def query_ids(
    user_id: str,
    folder: str,
    mailbox_id: str | None,
    filters: list[dict],
    limit: int = 0,
    allow_unfiltered: bool = False,
) -> list[str]:

    # Prevent searches without filters unless allowed
    if not filters and not allow_unfiltered:
        return []

    # Get folder filtering conditions
    clauses = folder_clauses(
        user_id,
        folder,
        mailbox_id,
    )

    # Combine folder conditions with action filters
    query = {
        "$and": clauses + filters
    }

    # Find emails sorted by newest first
    cursor = (
        email_metadata_col()
        .find(query, {"_id": 1})
        .sort("date", -1)
    )

    # Apply limit if provided
    if limit > 0:
        cursor = cursor.limit(limit)

    # Extract email IDs
    email_ids = []

    for email in cursor:
        email_ids.append(email["_id"])

    return email_ids


# --------------------------------------------------
# Find Single Email
# --------------------------------------------------

def find_email(
    user_id: str,
    email_id: str,
) -> dict | None:

    email = store.find_email(
        user_id,
        email_id,
    )

    return email


# --------------------------------------------------
# Update Email Fields
# --------------------------------------------------

def update_emails(
    user_id: str,
    email_ids: list[str],
    fields: dict,
) -> dict:

    result = store.update_emails(
        user_id,
        email_ids,
        fields,
    )

    return result


# --------------------------------------------------
# Move Emails
# --------------------------------------------------

def move_emails(
    user_id: str,
    email_ids: list[str],
    action_name: str,
) -> dict:

    result = store.move_emails(
        user_id,
        email_ids,
        action_name,
    )

    return result


# --------------------------------------------------
# Snooze Emails
# --------------------------------------------------

def snooze_emails(
    user_id: str,
    email_ids: list[str],
    hours: int,
) -> dict:

    result = store.snooze_emails(
        user_id,
        email_ids,
        hours,
    )

    return result



"""Data access layer for email intelligence."""

from datetime import datetime

from api.controllers.mail import bodies
from api.controllers.mail.store import find_email
from database.db import email_metadata_col


# --------------------------------------------------
# Get Email Document
# --------------------------------------------------

def get_email_doc(
    user_id: str,
    email_id: str,
) -> dict | None:

    # Find email belonging to the user
    email = find_email(
        user_id,
        email_id,
    )

    return email


# --------------------------------------------------
# Get Email HTML Content
# --------------------------------------------------

def get_email_html_map(email_id: str) -> dict:

    # Retrieve HTML content for email messages
    html_map = bodies.html_by_message(
        email_id
    )

    return html_map


# --------------------------------------------------
# Save AI-Generated Thread Summary
# --------------------------------------------------

def save_thread_summary(
    email_id: str,
    summary: str,
    replies: int,
    now: datetime,
) -> None:

    # Find email by ID
    query = {
        "_id": email_id
    }

    # Prepare summary fields
    updates = {
        "$set": {
            "ai_summary": summary,
            "thread_summary_at": now,
            "thread_summary_reply_count": replies,
        }
    }

    # Save summary in MongoDB
    email_metadata_col().update_one(
        query,
        updates,
    )


# --------------------------------------------------
# Find Unanswered Inbox Emails for Follow-up
# --------------------------------------------------

def find_unanswered_inbox_emails(
    user_id: str,
    older_than: datetime,
    limit: int = 50,
) -> list[dict]:
    """Find received emails in the inbox that have not received a reply."""
    query = {
        "user_id": user_id,
        "state": "inbox",
        "date": {"$lte": older_than},
        "$or": [
            {"sent_replies": {"$exists": False}},
            {"sent_replies": {"$size": 0}},
        ],
    }

    projection = {
        "_id": 1,
        "message_id": 1,
        "date": 1,
        "subject": 1,
        "from_name": 1,
        "from_email": 1,
        "preview": 1,
        "body_text": 1,
        "priority": 1,
        "is_starred": 1,
        "labels": 1,
    }

    cursor = (
        email_metadata_col()
        .find(query, projection)
        .sort("date", -1)
        .limit(limit)
    )

    return list(cursor)



"""Data access layer for user profiles learned from emails."""

from api.controllers.mail.queries import (
    SENT,
    SPAM,
    TRASHED,
)

from database.db import (
    agent_profiles_col,
    email_metadata_col,
)


# --------------------------------------------------
# Find Cached User Profile
# --------------------------------------------------

def find_cached_profile(user_id: str) -> dict | None:

    # Find the user's stored profile
    query = {
        "user_id": user_id
    }

    profile = agent_profiles_col().find_one(query)

    return profile


# --------------------------------------------------
# Build Base Email Query
# --------------------------------------------------

def base_query(
    user_id: str,
    mailbox_id: str | None,
) -> dict:

    # Include user's emails, excluding trash and spam
    query = {
        "user_id": user_id,
        "state": {
            "$nin": [TRASHED, SPAM]
        },
    }

    # Apply mailbox filter if provided
    if mailbox_id:
        query["mailbox_id"] = mailbox_id

    return query


# --------------------------------------------------
# Get User Profile Statistics
# --------------------------------------------------

def profile_statistics(
    user_id: str,
    mailbox_id: str | None,
) -> dict:

    # Step 1: Get email collection
    collection = email_metadata_col()

    # Step 2: Build base query
    query = base_query(
        user_id,
        mailbox_id,
    )

    # Step 3: Build received-email query
    received = {
        **query,
        "state": {
            "$ne": SENT
        },
    }

    # Step 4: Build top senders aggregation
    pipeline = [
        # Find received emails with a sender address
        {
            "$match": {
                **received,
                "from_email": {
                    "$nin": [None, ""]
                },
            }
        },

        # Group emails by sender address
        {
            "$group": {
                "_id": {
                    "$toLower": "$from_email"
                },

                "name": {
                    "$first": "$from_name"
                },

                "count": {
                    "$sum": 1
                },
            }
        },

        # Sort senders by email count
        {
            "$sort": {
                "count": -1
            }
        },

        # Return at most 15 senders
        {
            "$limit": 15
        },
    ]

    # Step 5: Execute aggregation
    top_senders = collection.aggregate(pipeline)

    # Step 6: Format sender information
    senders = []

    for row in top_senders:
        senders.append({
            "email": row["_id"],
            "name": row.get("name") or "",
            "count": row["count"],
        })

    # Step 7: Count all matching emails
    total = collection.count_documents(
        query
    )

    # Step 8: Count unread received emails
    unread_query = {
        **received,
        "read": False,
    }

    unread = collection.count_documents(
        unread_query
    )

    # Step 9: Count starred emails
    starred_query = {
        **query,
        "starred": True,
    }

    starred = collection.count_documents(
        starred_query
    )

    # Step 10: Return profile statistics
    return {
        "total": total,
        "unread": unread,
        "starred": starred,
        "top_senders": senders,
    }


# --------------------------------------------------
# Get Sample Emails for AI Analysis
# --------------------------------------------------

def find_sample_emails(
    user_id: str,
    mailbox_id: str | None,
    limit: int = 40,
) -> list[dict]:

    # Step 1: Build email query
    query = base_query(
        user_id,
        mailbox_id,
    )

    # Step 2: Select fields required for AI analysis
    projection = {
        "from_name": 1,
        "from_email": 1,
        "to": 1,
        "subject": 1,
        "date": 1,
        "preview": 1,
        "state": 1,
        "sent_replies": 1,
    }

    # Step 3: Find recent emails
    emails = (
        email_metadata_col()
        .find(query, projection)
        .sort("date", -1)
        .limit(limit)
    )

    # Step 4: Return email documents
    return list(emails)


# --------------------------------------------------
# Save Cached User Profile
# --------------------------------------------------

def save_cached_profile(
    user_id: str,
    scope: str,
    stored: dict,
) -> None:

    # Step 1: Find user's profile document
    query = {
        "user_id": user_id
    }

    # Step 2: Prepare profile cache update
    updates = {
        "$set": {
            f"scopes.{scope}": stored
        },

        "$setOnInsert": {
            "user_id": user_id
        },
    }

    # Step 3: Insert or update cached profile
    agent_profiles_col().update_one(
        query,
        updates,
        upsert=True,
    )
