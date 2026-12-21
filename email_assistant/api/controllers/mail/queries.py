
"""MongoDB query helpers for email folders, states, and dates."""

from datetime import datetime, timezone


# --------------------------------------------------
# Email States
# --------------------------------------------------

INBOX = "inbox"
SENT = "sent"
ARCHIVED = "archived"
TRASHED = "trashed"
SPAM = "spam"

STATES = (
    INBOX,
    SENT,
    ARCHIVED,
    TRASHED,
    SPAM,
)


# --------------------------------------------------
# Email Folders
# --------------------------------------------------

# Folder names used by the frontend
FOLDERS = (
    "inbox",
    "sent",
    "trash",
    "spam",
    "archive",
    "star",
    "snoozed",
)


# Map frontend folder names to database states
_FOLDER_STATE = {
    "inbox": INBOX,
    "sent": SENT,
    "trash": TRASHED,
    "spam": SPAM,
    "archive": ARCHIVED,
}


# ==================================================
# SNOOZE FILTERING
# ==================================================


# --------------------------------------------------
# Filter Emails That Are Not Snoozed
# --------------------------------------------------

def not_snoozed(now: datetime) -> dict:
    """Match emails that are not currently snoozed."""

    return {
        "$or": [
            # Email has no snooze date
            {
                "snoozed_until": None
            },

            # Snooze time has passed
            {
                "snoozed_until": {
                    "$lte": now
                }
            },
        ]
    }


# ==================================================
# FOLDER FILTERING
# ==================================================


# --------------------------------------------------
# Build Folder-Specific Conditions
# --------------------------------------------------

def _folder_clauses(
    folder: str,
    now: datetime,
) -> list[dict]:

    # Starred folder
    if folder == "star":
        return [
            {"starred": True},
            {
                "state": {
                    "$nin": [TRASHED, SPAM]
                }
            },
        ]

    # Snoozed folder
    if folder == "snoozed":
        return [
            {"state": INBOX},
            {
                "snoozed_until": {
                    "$gt": now
                }
            },
        ]

    # Get database state for the folder
    # Unknown folders default to INBOX
    state = _FOLDER_STATE.get(
        folder,
        INBOX,
    )

    # Inbox excludes currently snoozed emails
    if state == INBOX:
        return [
            {"state": INBOX},
            not_snoozed(now),
        ]

    # Other folders filter by state
    return [
        {"state": state}
    ]


# --------------------------------------------------
# Build User's Folder Conditions
# --------------------------------------------------

def folder_clauses(
    user_id: str,
    folder: str | None = "inbox",
    mailbox_id: str | None = None,
    now: datetime | None = None,
) -> list[dict]:
    """Build MongoDB conditions for a user's virtual email folder."""

    # Step 1: Get current UTC time if not provided
    now = now or datetime.now(timezone.utc)

    # Step 2: Filter emails by user
    clauses: list[dict] = [
        {"user_id": user_id}
    ]

    # Step 3: Optionally filter by mailbox
    if mailbox_id:
        clauses.append({
            "mailbox_id": mailbox_id
        })

    # Step 4: Validate folder name
    if folder in FOLDERS:
        selected_folder = folder
    else:
        selected_folder = INBOX

    # Step 5: Get folder-specific conditions
    folder_filters = _folder_clauses(
        selected_folder,
        now,
    )

    # Step 6: Combine all conditions
    return clauses + folder_filters


# --------------------------------------------------
# Build Complete Folder Query
# --------------------------------------------------

def folder_query(
    user_id: str,
    folder: str | None = "inbox",
    mailbox_id: str | None = None,
    now: datetime | None = None,
) -> dict:

    # Get user and folder conditions
    clauses = folder_clauses(
        user_id,
        folder,
        mailbox_id,
        now,
    )

    # Require all conditions to match
    return {
        "$and": clauses
    }


# ==================================================
# EMAIL SCOPE FILTERING
# ==================================================


# --------------------------------------------------
# Filter Emails by User and Mailbox
# --------------------------------------------------

def scope(
    user_id: str,
    mailbox_id: str | None = None,
) -> dict:
    """Match all emails belonging to a user or a selected mailbox."""

    # Filter by user
    query = {
        "user_id": user_id
    }

    # Optionally filter by mailbox
    if mailbox_id:
        query["mailbox_id"] = mailbox_id

    return query


# --------------------------------------------------
# Filter Received Emails
# --------------------------------------------------

def received(
    user_id: str,
    mailbox_id: str | None = None,
) -> dict:
    """Match emails that are not in the sent state."""

    # Get user and mailbox filters
    query = scope(
        user_id,
        mailbox_id,
    )

    # Exclude sent emails
    return {
        **query,
        "state": {
            "$ne": SENT
        },
    }


# ==================================================
# DATE FILTERING
# ==================================================


# --------------------------------------------------
# Get Start of UTC Day
# --------------------------------------------------

def start_of_utc_day(now: datetime) -> datetime:
    """Return midnight UTC for the given date."""

    # Convert datetime to UTC
    utc_time = now.astimezone(
        timezone.utc
    )

    # Set time to 00:00:00
    return utc_time.replace(
        hour=0,
        minute=0,
        second=0,
        microsecond=0,
    )


# --------------------------------------------------
# Filter Emails Received Since a Date
# --------------------------------------------------

def received_since(start: datetime) -> dict:
    """Match emails originally received at or after the given date."""

    return {
        "$or": [
            # Use original arrival date when available
            {
                "original_date": {
                    "$gte": start
                }
            },

            # Use date when original_date is missing or null
            {
                "original_date": None,
                "date": {
                    "$gte": start
                },
            },
        ]
    }


# --------------------------------------------------
# Filter Emails in a Date Range
# --------------------------------------------------

def received_in_range(
    date_from: datetime | None,
    date_to: datetime | None,
) -> dict | None:
    """Match emails whose arrival or activity date falls in [date_from, date_to]."""

    if not date_from and not date_to:
        return None

    date_range: dict = {}
    if date_from:
        date_range["$gte"] = date_from
    if date_to:
        date_range["$lte"] = date_to

    return {
        "$or": [
            {"original_date": date_range},
            {"date": date_range},
        ]
    }
