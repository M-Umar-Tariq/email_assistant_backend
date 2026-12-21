
"""Data access layer for user settings."""

from datetime import datetime, timezone

from api.controllers.mail.queries import folder_query

from database.db import (
    email_metadata_col,
    user_settings_col,
)


# --------------------------------------------------
# Find User Settings
# --------------------------------------------------

def find_user_settings(user_id: str) -> dict | None:

    # Find settings belonging to the user
    query = {
        "user_id": user_id
    }

    settings = user_settings_col().find_one(query)

    return settings


# --------------------------------------------------
# Insert Default Settings
# --------------------------------------------------

def insert_default_settings(
    user_id: str,
    default_settings: dict,
) -> None:

    # Find settings for the user
    query = {
        "user_id": user_id
    }

    # Insert defaults only if no settings document exists
    updates = {
        "$setOnInsert": {
            "user_id": user_id,
            **default_settings,
            "updated_at": datetime.now(timezone.utc),
        }
    }

    user_settings_col().update_one(
        query,
        updates,
        upsert=True,
    )


# --------------------------------------------------
# Update User Settings
# --------------------------------------------------

def update_user_settings(
    user_id: str,
    data: dict,
) -> None:

    # Find user's settings
    query = {
        "user_id": user_id
    }

    # Prepare updated settings
    updates = {
        "$set": {
            **data,
            "updated_at": datetime.now(timezone.utc),
        }
    }

    # Update existing settings document
    user_settings_col().update_one(
        query,
        updates,
    )


# --------------------------------------------------
# Get Automatic Sync Interval
# --------------------------------------------------

def get_auto_sync_minutes_val(
    user_id: str,
) -> int | None:

    # Find only the automatic sync setting
    query = {
        "user_id": user_id
    }

    projection = {
        "auto_sync_minutes": 1
    }

    doc = user_settings_col().find_one(
        query,
        projection,
    )

    # Return None if settings do not exist
    if not doc:
        return None

    return doc.get("auto_sync_minutes")


# --------------------------------------------------
# Fetch Inbox Emails for Relabeling
# --------------------------------------------------

def fetch_inbox_emails_for_relabel(
    user_id: str,
) -> list[dict]:

    # Build inbox filtering query
    query = folder_query(
        user_id,
        "inbox",
    )

    # Select only fields needed for classification
    projection = {
        "subject": 1,
        "from_name": 1,
        "from_email": 1,
        "preview": 1,
    }

    # Retrieve matching inbox emails
    emails = email_metadata_col().find(
        query,
        projection,
    )

    return list(emails)


# --------------------------------------------------
# Update Email Classification
# --------------------------------------------------

def update_email_classification(
    email_id: str,
    labels: list[str],
    priority: str,
) -> None:

    # Find email by ID
    query = {
        "_id": email_id
    }

    # Update labels and priority
    updates = {
        "$set": {
            "labels": labels,
            "priority": priority,
        }
    }

    email_metadata_col().update_one(
        query,
        updates,
    )


# --------------------------------------------------
# Count Emails for Relabeling
# --------------------------------------------------

def count_relabel_targets(user_id: str) -> int:

    # Build inbox filtering query
    query = folder_query(
        user_id,
        "inbox",
    )

    # Count all matching inbox emails
    count = email_metadata_col().count_documents(
        query
    )

    return count
