
"""Data access layer for calendar meetings."""

from datetime import datetime

from database.db import meetings_col


# --------------------------------------------------
# Find User Meeting Time Windows
# --------------------------------------------------

def find_user_meeting_windows(user_id: str) -> list[dict]:

    # Find meetings belonging to the user
    query = {
        "user_id": user_id
    }

    # Retrieve start and end times
    meetings = (
        meetings_col()
        .find(query, {"start": 1, "end": 1})
        .sort("start", 1)
    )

    return list(meetings)


# --------------------------------------------------
# Update Meeting Conflict Flags
# --------------------------------------------------

def set_conflict_flags(
    user_id: str,
    conflicting_ids: list[str],
) -> None:

    # Mark overlapping meetings as conflicting
    conflicting_query = {
        "user_id": user_id,
        "_id": {
            "$in": conflicting_ids
        },
    }

    meetings_col().update_many(
        conflicting_query,
        {"$set": {"conflict": True}},
    )

    # Mark all other meetings as non-conflicting
    non_conflicting_query = {
        "user_id": user_id,
        "_id": {
            "$nin": conflicting_ids
        },
    }

    meetings_col().update_many(
        non_conflicting_query,
        {"$set": {"conflict": False}},
    )


# --------------------------------------------------
# Find Meetings
# --------------------------------------------------

def find_meetings(query: dict) -> list[dict]:

    # Retrieve meetings sorted by start time
    meetings = (
        meetings_col()
        .find(query)
        .sort("start", 1)
    )

    return list(meetings)


# --------------------------------------------------
# Find Overlapping Meeting Titles
# --------------------------------------------------

def find_overlapping_titles(
    user_id: str,
    start: datetime,
    end: datetime,
    exclude_id: str | None = None,
) -> list[str]:

    # Find meetings overlapping the provided time range
    query = {
        "user_id": user_id,
        "start": {
            "$lt": end
        },
        "end": {
            "$gt": start
        },
    }

    # Optionally exclude one meeting
    if exclude_id:
        query["_id"] = {
            "$ne": exclude_id
        }

    # Retrieve only meeting titles
    meetings = meetings_col().find(
        query,
        {"title": 1},
    )

    # Extract titles
    titles = []

    for meeting in meetings:
        titles.append(
            meeting.get("title", "Meeting")
        )

    return titles


# --------------------------------------------------
# Insert Meeting
# --------------------------------------------------

def insert_meeting(doc: dict) -> None:

    meetings_col().insert_one(doc)


# --------------------------------------------------
# Find Meeting by ID
# --------------------------------------------------

def find_meeting_by_id(
    meeting_id: str,
    user_id: str | None = None,
) -> dict | None:

    # Match meeting ID
    query = {
        "_id": meeting_id
    }

    # Apply user filter when provided
    if user_id is not None:
        query["user_id"] = user_id

    return meetings_col().find_one(query)


# --------------------------------------------------
# Find Meeting by Email
# --------------------------------------------------

def find_meeting_by_email(
    user_id: str,
    email_id: str,
) -> dict | None:

    query = {
        "user_id": user_id,
        "email_id": email_id,
    }

    return meetings_col().find_one(query)


# --------------------------------------------------
# Update Meeting
# --------------------------------------------------

def update_meeting(
    meeting_id: str,
    updates: dict,
) -> None:

    # Find meeting
    query = {
        "_id": meeting_id
    }

    # Apply requested updates
    update_data = {
        "$set": updates
    }

    meetings_col().update_one(
        query,
        update_data,
    )


# --------------------------------------------------
# Delete Meeting
# --------------------------------------------------

def delete_meeting(
    user_id: str,
    meeting_id: str,
) -> int:

    # Find meeting belonging to user
    query = {
        "_id": meeting_id,
        "user_id": user_id,
    }

    # Delete meeting
    result = meetings_col().delete_one(query)

    return result.deleted_count



"""Data access layer for meeting suggestions."""

from api.controllers.mail.queries import folder_clauses

from api.controllers.mail.serialization import (
    LIST_PROJECTION,
    serialize_email,
)

from api.controllers.mail.store import find_email
from database.db import email_metadata_col


# --------------------------------------------------
# Find Emails with Detected Meetings
# --------------------------------------------------

def find_emails_with_meetings(
    user_id: str,
    mailbox_id: str | None,
    status: str | None,
    statuses: tuple[str, ...],
) -> tuple[list[dict], dict[str, int]]:

    # Get email metadata collection
    collection = email_metadata_col()

    # Step 1: Build base inbox filters
    base_filters = [
        *folder_clauses(
            user_id,
            "inbox",
            mailbox_id,
        ),
        {
            "detected_meeting": {
                "$ne": None
            }
        },
    ]

    # Step 2: Count meetings for each status
    counts = {}

    for meeting_status in statuses:

        count_query = {
            "$and": [
                *base_filters,
                {
                    "meeting_status": meeting_status
                },
            ]
        }

        counts[meeting_status] = collection.count_documents(
            count_query
        )

    # Step 3: Apply optional meeting status filter
    filters = base_filters.copy()

    if status in counts:
        filters.append({
            "meeting_status": status
        })

    query = {
        "$and": filters
    }

    # Step 4: Find matching emails
    docs = (
        collection
        .find(query, dict(LIST_PROJECTION))
        .sort("date", -1)
        .limit(200)
    )

    # Step 5: Serialize email documents
    emails = []

    for doc in docs:
        emails.append(
            serialize_email(doc)
        )

    # Step 6: Return emails and status counts
    return emails, counts


# --------------------------------------------------
# Find Email Document
# --------------------------------------------------

def find_email_doc(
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
# Mark Meeting as Added
# --------------------------------------------------

def mark_meeting_added(
    email_id: str,
    meeting_id: str,
) -> None:

    # Find email by ID
    query = {
        "_id": email_id
    }

    # Update meeting status and calendar meeting ID
    updates = {
        "$set": {
            "meeting_status": "added",
            "meeting_id": meeting_id,
        }
    }

    email_metadata_col().update_one(
        query,
        updates,
    )


# --------------------------------------------------
# Dismiss Detected Meeting
# --------------------------------------------------

def dismiss_detected_meeting(
    user_id: str,
    email_id: str,
) -> bool:

    # Find user's email with a detected meeting
    query = {
        "_id": email_id,
        "user_id": user_id,
        "detected_meeting": {
            "$ne": None
        },
    }

    # Update meeting status
    updates = {
        "$set": {
            "meeting_status": "dismissed"
        }
    }

    # Execute database update
    result = email_metadata_col().update_one(
        query,
        updates,
    )

    # Return whether an email was matched
    return bool(result.matched_count)
