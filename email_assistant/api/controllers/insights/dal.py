
"""Data access layer for email analytics."""

from datetime import datetime

from api.controllers.mail.queries import folder_clauses, received
from database.db import email_metadata_col


# --------------------------------------------------
# Build Received Email Query
# --------------------------------------------------

def received_query(
    user_id: str,
    mailbox_id: str | None,
    start: datetime | None = None,
    end: datetime | None = None,
) -> dict:
    """Get received emails, optionally between start and end."""

    query = received(user_id, mailbox_id)

    # Apply date filters
    if start or end:
        date_filter = {}

        if start:
            date_filter["$gte"] = start

        if end:
            date_filter["$lt"] = end

        query["original_date"] = date_filter

    return query


# --------------------------------------------------
# Count Received Emails
# --------------------------------------------------

def count_received(
    user_id: str,
    mailbox_id: str | None = None,
    start: datetime | None = None,
    end: datetime | None = None,
) -> int:

    query = received_query(
        user_id,
        mailbox_id,
        start,
        end,
    )

    count = email_metadata_col().count_documents(query)

    return count


# --------------------------------------------------
# Count Unread Received Emails
# --------------------------------------------------

def count_unread_received(
    user_id: str,
    mailbox_id: str | None = None,
    start: datetime | None = None,
    end: datetime | None = None,
) -> int:

    query = received_query(
        user_id,
        mailbox_id,
        start,
        end,
    )

    query = {
        **query,
        "read": False,
    }

    count = email_metadata_col().count_documents(query)

    return count


# --------------------------------------------------
# Count Unread Inbox Emails
# --------------------------------------------------

def count_inbox_unread(
    user_id: str,
    mailbox_id: str | None = None,
) -> int:

    # Get inbox filtering conditions
    conditions = folder_clauses(
        user_id,
        "inbox",
        mailbox_id,
    )

    conditions.append({
        "read": False
    })

    query = {
        "$and": conditions
    }

    count = email_metadata_col().count_documents(query)

    return count


# --------------------------------------------------
# Aggregate Daily Email Volume
# --------------------------------------------------

def aggregate_daily_volume(
    user_id: str,
    mailbox_id: str | None,
    first_day: datetime,
) -> dict[str, int]:

    query = received_query(
        user_id,
        mailbox_id,
        first_day,
    )

    pipeline = [
        # Filter received emails
        {
            "$match": query
        },

        # Group emails by date
        {
            "$group": {
                "_id": {
                    "$dateToString": {
                        "format": "%Y-%m-%d",
                        "date": "$original_date",
                    }
                },
                "received": {
                    "$sum": 1
                },
            }
        },
    ]

    rows = email_metadata_col().aggregate(pipeline)

    daily_volume = {}

    for row in rows:
        date = row["_id"]
        count = row["received"]

        daily_volume[date] = count

    return daily_volume


# --------------------------------------------------
# Aggregate Top Email Senders
# --------------------------------------------------

def aggregate_top_senders(
    user_id: str,
    limit: int,
    mailbox_id: str | None = None,
) -> list[dict]:

    # Get inbox conditions
    conditions = folder_clauses(
        user_id,
        "inbox",
        mailbox_id,
    )

    # Exclude emails with missing sender addresses
    conditions.append({
        "from_email": {
            "$nin": [None, ""]
        }
    })

    pipeline = [
        # Filter inbox emails
        {
            "$match": {
                "$and": conditions
            }
        },

        # Group emails by sender
        {
            "$group": {
                "_id": {
                    "$toLower": "$from_email"
                },
                "count": {
                    "$sum": 1
                },
                "name": {
                    "$first": "$from_name"
                },
            }
        },

        # Sort by email count
        {
            "$sort": {
                "count": -1
            }
        },

        # Limit results
        {
            "$limit": limit
        },
    ]

    rows = email_metadata_col().aggregate(pipeline)

    senders = []

    for row in rows:
        senders.append({
            "email": row["_id"],
            "name": row.get("name") or "",
            "count": row["count"],
        })

    return senders


# --------------------------------------------------
# Aggregate Email Label Counts
# --------------------------------------------------

def aggregate_label_counts(
    user_id: str,
    mailbox_id: str | None,
    start: datetime,
) -> list[dict]:

    query = received_query(
        user_id,
        mailbox_id,
        start,
    )

    pipeline = [
        # Filter emails by user and date
        {
            "$match": query
        },

        # Separate individual labels
        {
            "$unwind": "$labels"
        },

        # Count emails for each label
        {
            "$group": {
                "_id": {
                    "$toLower": "$labels"
                },
                "count": {
                    "$sum": 1
                },
            }
        },

        # Sort by count
        {
            "$sort": {
                "count": -1
            }
        },
    ]

    rows = email_metadata_col().aggregate(pipeline)

    return list(rows)


# --------------------------------------------------
# Count Distinct Email Senders
# --------------------------------------------------

def count_distinct_senders(
    user_id: str,
    mailbox_id: str | None,
    start: datetime | None = None,
    end: datetime | None = None,
) -> int:

    # Get received email filters
    query = received_query(
        user_id,
        mailbox_id,
        start,
        end,
    )

    # Exclude missing sender addresses
    query = {
        **query,
        "from_email": {
            "$nin": [None, ""]
        },
    }

    pipeline = [
        # Filter received emails
        {
            "$match": query
        },

        # Group by unique sender email
        {
            "$group": {
                "_id": {
                    "$toLower": "$from_email"
                }
            }
        },

        # Count unique senders
        {
            "$count": "count"
        },
    ]

    rows = list(
        email_metadata_col().aggregate(pipeline)
    )

    if rows:
        return rows[0]["count"]

    return 0



"""Data access layer for daily briefing."""

from datetime import datetime

from api.controllers.mail.queries import (
    folder_clauses,
    received_since,
    start_of_utc_day,
)

from database.db import (
    email_metadata_col,
    mailboxes_col,
)


# --------------------------------------------------
# List User Mailboxes
# --------------------------------------------------

def list_mailboxes(
    user_id: str,
    mailbox_id: str | None = None,
) -> list[dict]:

    # Find mailboxes belonging to the user
    query = {
        "user_id": user_id
    }

    # Retrieve mailboxes sorted by creation date
    mailboxes = list(
        mailboxes_col()
        .find(query)
        .sort("created_at", 1)
    )

    # Filter by mailbox ID if provided
    results = []

    for mailbox in mailboxes:
        if not mailbox_id or str(mailbox["_id"]) == mailbox_id:
            results.append(mailbox)

    return results


# --------------------------------------------------
# Get Daily Briefing Statistics
# --------------------------------------------------

def get_briefing_stats(
    user_id: str,
    mailbox_id: str | None,
    now: datetime,
) -> dict:

    emails = email_metadata_col()

    # Get inbox filtering conditions
    inbox_clauses = folder_clauses(
        user_id,
        "inbox",
        mailbox_id,
        now,
    )

    # Filter unread inbox emails
    unread = [
        *inbox_clauses,
        {"read": False},
    ]

    # Filter today's inbox emails
    today_filter = received_since(
        start_of_utc_day(now)
    )

    today = [
        *inbox_clauses,
        today_filter,
    ]

    # Filter today's unread emails
    today_unread = [
        *today,
        {"read": False},
    ]

    # Filter today's high-priority emails
    high_priority = [
        *today,
        {"priority": "high"},
    ]

    # Count emails
    today_total_count = emails.count_documents({
        "$and": today
    })

    today_unread_count = emails.count_documents({
        "$and": today_unread
    })

    total_emails_count = emails.count_documents({
        "$and": inbox_clauses
    })

    total_unread_count = emails.count_documents({
        "$and": unread
    })

    unread_total_count = emails.count_documents({
        "$and": unread
    })

    high_priority_count = emails.count_documents({
        "$and": high_priority
    })

    return {
        "today_total": today_total_count,
        "today_unread": today_unread_count,
        "total_emails": total_emails_count,
        "total_unread": total_unread_count,
        "unread_total": unread_total_count,
        "high_priority": high_priority_count,
    }


# --------------------------------------------------
# Get Statistics for a Specific Mailbox
# --------------------------------------------------

def get_mailbox_row_stats(
    user_id: str,
    mailbox_id_str: str,
    now: datetime,
) -> dict:

    emails = email_metadata_col()

    # Get mailbox inbox conditions
    inbox_mb = folder_clauses(
        user_id,
        "inbox",
        mailbox_id_str,
        now,
    )

    # Get today's date filter
    today_mb = received_since(
        start_of_utc_day(now)
    )

    # Today's emails
    today_query = {
        "$and": [
            *inbox_mb,
            today_mb,
        ]
    }

    # Today's unread emails
    today_unread_query = {
        "$and": [
            *inbox_mb,
            today_mb,
            {"read": False},
        ]
    }

    # All inbox emails
    total_query = {
        "$and": inbox_mb
    }

    # All unread inbox emails
    unread_query = {
        "$and": [
            *inbox_mb,
            {"read": False},
        ]
    }

    # Count emails
    today_total = emails.count_documents(today_query)

    today_unread = emails.count_documents(
        today_unread_query
    )

    total_emails = emails.count_documents(total_query)

    total_unread = emails.count_documents(unread_query)

    unread = emails.count_documents(unread_query)

    return {
        "today_total": today_total,
        "today_unread": today_unread,
        "total_emails": total_emails,
        "total_unread": total_unread,
        "unread": unread,
    }


# --------------------------------------------------
# Find Today's Emails for a Mailbox
# --------------------------------------------------

def find_today_mailbox_emails(
    user_id: str,
    mailbox_id_str: str,
    now: datetime,
    limit: int,
) -> list[dict]:

    # Get inbox filtering conditions
    inbox_clauses = folder_clauses(
        user_id,
        "inbox",
        mailbox_id_str,
        now,
    )

    # Get today's date filter
    today_filter = received_since(
        start_of_utc_day(now)
    )

    # Combine conditions
    clauses = [
        *inbox_clauses,
        today_filter,
    ]

    query = {
        "$and": clauses
    }

    # Select required email fields
    projection = {
        "subject": 1,
        "from_name": 1,
        "from_email": 1,
        "priority": 1,
        "read": 1,
    }

    # Fetch today's emails, newest first
    emails = (
        email_metadata_col()
        .find(query, projection)
        .sort("date", -1)
        .limit(limit)
    )

    return list(emails)
