
"""Services for browsing, filtering, and managing inbox data."""

import re
from datetime import datetime, timezone

from api.controllers.mail import dal

from api.controllers.mail.queries import (
    folder_clauses,
    received_since,
    start_of_utc_day,
)

from api.controllers.mail.serialization import (
    iso,
    serialize_email_detail,
)


# --------------------------------------------------
# Constants
# --------------------------------------------------

INBOX_PRESETS = {
    "today",
    "today_unread",
    "today_replied",
    "today_unreplied",
    "total_unread",
    "total_replied",
    "total_unreplied",
}

MAX_FUZZY_TOKEN_LENGTH = 40


# Fields used to search for people
_PEOPLE_FIELDS = (
    "from_name",
    "from_email",
    "to.name",
    "to.email",
    "cc.name",
    "cc.email",
    "thread_replies.from_name",
    "thread_replies.from_email",
    "sent_replies.to",
)


# Fields used for keyword searches
_TEXT_FIELDS = (
    "subject",
    "preview",
    "body_text",
    "from_name",
    "from_email",
    "to.name",
    "to.email",
    "attachments.filename",
    "thread_replies.body",
    "thread_replies.from_name",
    "thread_replies.from_email",
    "sent_replies.body",
)


# --------------------------------------------------
# Get Email Details
# --------------------------------------------------

def get_email(
    user_id: str,
    email_id: str,
) -> dict | None:

    # Find the selected email
    doc = dal.find_email_doc(
        user_id,
        email_id,
    )

    if not doc:
        return None

    # Convert email into API response format
    return serialize_email_detail(doc)


# ==================================================
# EMAIL FILTERING
# ==================================================


# --------------------------------------------------
# Create Fuzzy Search Pattern
# --------------------------------------------------

def _token_regex(token: str) -> dict:
    """Match text without case sensitivity or internal punctuation."""

    # Extract letters and numbers
    letters = [
        character
        for character in token
        if character.isalnum()
    ]

    # Allow optional punctuation between characters
    if letters and len(letters) <= MAX_FUZZY_TOKEN_LENGTH:

        pattern = "[^a-z0-9]?".join(
            re.escape(character)
            for character in letters
        )

    else:
        # Use literal matching for longer tokens
        pattern = re.escape(token.strip())

    return {
        "$regex": pattern,
        "$options": "i",
    }


# --------------------------------------------------
# Search Token Across Multiple Fields
# --------------------------------------------------

def _any_field(
    fields: tuple[str, ...],
    token: str,
) -> dict:

    # Create regex for the token
    regex = _token_regex(token)

    # Search across all provided fields
    conditions = []

    for field in fields:
        conditions.append({
            field: regex
        })

    return {
        "$or": conditions
    }


# --------------------------------------------------
# Match All Words in a Phrase
# --------------------------------------------------

def _all_tokens(
    fields: tuple[str, ...],
    phrase: str,
) -> dict | None:
    """Require every word to match at least one searchable field."""

    # Split phrase into words
    tokens = [
        token
        for token in phrase.split()
        if token.strip()
    ]

    if not tokens:
        return None

    # Create a search condition for each word
    clauses = []

    for token in tokens:
        clauses.append(
            _any_field(fields, token)
        )

    # Return a single condition if only one word exists
    if len(clauses) == 1:
        return clauses[0]

    # Require every word to match
    return {
        "$and": clauses
    }


# --------------------------------------------------
# Build Inbox Preset Filters
# --------------------------------------------------

def _preset_clauses(
    preset: str,
    now: datetime,
) -> list[dict]:

    clauses = []

    # Filter today's emails
    if preset.startswith("today"):
        today = start_of_utc_day(now)

        clauses.append(
            received_since(today)
        )

    # Filter unread emails
    if preset.endswith("_unread"):
        clauses.append({
            "read": False
        })

    # Filter emails without replies
    elif preset.endswith("_unreplied"):
        clauses.append({
            "replied_at": None
        })

    # Filter replied emails
    elif preset.endswith("_replied"):
        clauses.append({
            "replied_at": {
                "$ne": None
            }
        })

    return clauses


# --------------------------------------------------
# Build Complete Email List Query
# --------------------------------------------------

def build_list_query(
    user_id: str,
    filters: dict,
) -> dict:

    now = datetime.now(timezone.utc)

    # Step 1: Determine folder
    folder = filters.get("folder") or "inbox"

    # Starred inbox view includes all starred emails
    if filters.get("starred_only") and folder == "inbox":
        folder = "star"

    # Get base folder conditions
    clauses = folder_clauses(
        user_id,
        folder,
        filters.get("mailbox_id"),
        now,
    )

    # Step 2: Apply inbox preset
    preset = filters.get("inbox_preset")

    if folder == "inbox" and preset in INBOX_PRESETS:
        clauses += _preset_clauses(
            preset,
            now,
        )

    # Step 3: Filter read/unread emails
    if (
        filters.get("unread_only")
        and not (preset and "_unread" in preset)
    ):
        clauses.append({
            "read": False
        })

    elif filters.get("read_only"):
        clauses.append({
            "read": True
        })

    # Step 4: Filter starred emails
    if filters.get("starred_only"):
        clauses.append({
            "starred": True
        })

    # Step 5: Filter by label
    if filters.get("label"):
        clauses.append({
            "labels": filters["label"]
        })

    # Step 6: Filter by priority
    if filters.get("priority"):
        clauses.append({
            "priority": filters["priority"]
        })

    # Step 7: Filter by subject
    if filters.get("subject"):

        subject = re.escape(
            filters["subject"]
        )

        clauses.append({
            "subject": {
                "$regex": subject,
                "$options": "i",
            }
        })

    # Step 8: Filter by sender name or email
    if filters.get("from_email"):

        sender_filter = _any_field(
            ("from_email", "from_name"),
            filters["from_email"],
        )

        clauses.append(sender_filter)

    # Step 9: Filter by date range
    if filters.get("date_from") or filters.get("date_to"):

        date_range = {}

        if filters.get("date_from"):
            date_range["$gte"] = filters["date_from"]

        if filters.get("date_to"):
            date_range["$lte"] = filters["date_to"]

        clauses.append({
            "date": date_range
        })

    # Step 10: Filter by attachment availability
    if filters.get("has_attachment") is not None:

        if filters["has_attachment"]:
            clauses.append({
                "has_attachment": True
            })

        else:
            clauses.append({
                "has_attachment": {
                    "$ne": True
                }
            })

    # Step 11: Filter by attachment filename
    if filters.get("attachment_filename"):

        filename = re.escape(
            filters["attachment_filename"]
        )

        clauses.append({
            "attachments.filename": {
                "$regex": filename,
                "$options": "i",
            }
        })

    # Step 12: Filter by participants
    people = []

    for name in filters.get("participants") or []:

        if name.strip():
            people.append(
                _any_field(_PEOPLE_FIELDS, name)
            )

    if people:

        # Match any participant
        if filters.get("participants_match") == "any":
            clauses.append({
                "$or": people
            })

        # Require all participant conditions
        else:
            clauses.append({
                "$and": people
            })

    # Step 13: Filter by keywords
    if filters.get("keywords"):

        keywords = _all_tokens(
            _TEXT_FIELDS,
            filters["keywords"],
        )

        if keywords:
            clauses.append(keywords)

    # Step 14: Filter by alternative keyword phrases
    phrases = []

    for phrase in filters.get("keywords_any") or []:

        phrase_filter = _all_tokens(
            _TEXT_FIELDS,
            phrase,
        )

        if phrase_filter:
            phrases.append(phrase_filter)

    if phrases:
        clauses.append({
            "$or": phrases
        })

    # Return complete MongoDB query
    return {
        "$and": clauses
    }


# --------------------------------------------------
# List Emails
# --------------------------------------------------

def list_emails(
    user_id: str,
    filters: dict,
    limit: int = 50,
    offset: int = 0,
) -> dict:

    # Build email filtering query
    query = build_list_query(
        user_id,
        filters,
    )

    # Execute database query with pagination
    result = dal.execute_list_query(
        query,
        limit,
        offset,
    )

    return result


# ==================================================
# EMAIL STATISTICS
# ==================================================


# --------------------------------------------------
# Get Email Statistics
# --------------------------------------------------

def email_stats(
    user_id: str,
    mailbox_id: str | None = None,
) -> dict:
    """Retrieve total and today's email statistics."""

    # Get current UTC time
    now = datetime.now(timezone.utc)

    # Get start of today
    today = start_of_utc_day(now)

    # Fetch statistics from database
    stats = dal.aggregate_email_stats(
        user_id,
        mailbox_id,
        now,
        today,
    )

    # Statistics returned by database
    stat_keys = (
        "grand_total",
        "total_unread",
        "total_replied",
        "total_replies_sent",
        "today_total",
        "today_unread",
        "today_replied",
        "today_replies_sent",
    )

    # Convert statistics to integers
    totals = {}

    for key in stat_keys:
        totals[key] = int(
            stats.get(key, 0)
        )

    # Calculate unreplied email counts
    totals["total_unreplied"] = (
        totals["grand_total"] - totals["total_replied"]
    )

    totals["today_unreplied"] = (
        totals["today_total"] - totals["today_replied"]
    )

    return totals


# --------------------------------------------------
# Get Folder Counts
# --------------------------------------------------

def folder_counts(
    user_id: str,
    mailbox_id: str | None = None,
) -> dict:
    """Get email counts for each virtual folder."""

    now = datetime.now(timezone.utc)

    # Fetch folder statistics
    counts = dal.aggregate_folder_counts(
        user_id,
        mailbox_id,
        now,
    )

    # Folder names
    folders = (
        "inbox",
        "inbox_total",
        "sent",
        "trash",
        "archive",
        "star",
        "spam",
        "snoozed",
    )

    # Format folder counts
    result = {}

    for folder in folders:
        result[folder] = int(
            counts.get(folder, 0)
        )

    return result


# --------------------------------------------------
# Get Unique Email Senders
# --------------------------------------------------

def unique_senders(
    user_id: str,
    mailbox_id: str | None = None,
) -> dict:

    # Fetch unique senders from database
    rows = dal.aggregate_unique_senders(
        user_id,
        mailbox_id,
    )

    senders = []

    # Format sender information
    for row in rows:

        sender = {
            "from_email": row["from_email"],
            "from_name": (
                row.get("from_name")
                or row["from_email"]
            ),
            "count": row["count"],
            "last_date": iso(
                row.get("last_date")
            ),
        }

        senders.append(sender)

    return {
        "unique_senders_count": len(senders),
        "senders": senders,
    }


# ==================================================
# EMAIL ATTACHMENTS
# ==================================================


# --------------------------------------------------
# Get Email Attachment
# --------------------------------------------------

def get_attachment(
    user_id: str,
    email_id: str,
    index: int,
) -> dict | None:

    # Find selected attachment
    attachment = dal.find_attachment(
        user_id,
        email_id,
        index,
    )

    return attachment


stats = email_stats



"""Services for organizing emails, including read status, 
starred status, folder moves, snoozing, and deletion.
"""

from api.controllers.mail import dal


# --------------------------------------------------
# Reuse Existing DAL Functions
# --------------------------------------------------

find_email = dal.find_email
delete_emails = dal.delete_emails
move_emails = dal.move_emails
snooze_emails = dal.snooze_emails


def delete_all_emails(user_id: str, mailbox_id: str | None = None) -> dict:
    return dal.delete_all_emails(user_id)


def update_emails(
    user_id: str,
    email_ids: list[str],
    fields: dict | None = None,
    read: bool | None = None,
    starred: bool | None = None,
    labels: list[str] | None = None,
    add_labels: list[str] | None = None,
    remove_labels: list[str] | None = None,
    **kwargs,
) -> dict:
    f = dict(fields) if fields else {}
    if read is not None:
        f["read"] = read
    if starred is not None:
        f["starred"] = starred
    if labels is not None:
        f["labels"] = labels
    if add_labels is not None:
        f["add_labels"] = add_labels
    if remove_labels is not None:
        f["remove_labels"] = remove_labels
    f.update(kwargs)
    return dal.update_emails(user_id, email_ids, f)


# Public functions exported by this module
__all__ = [
    "delete_all_emails",
    "delete_emails",
    "move_emails",
    "snooze_emails",
    "update_emails",
    "mark_all",
    "delete_thread_message",
    "find_email",
]


# --------------------------------------------------
# Mark All Inbox Emails as Read or Unread
# --------------------------------------------------

def mark_all(
    user_id: str,
    read: bool,
    mailbox_id: str | None = None,
) -> dict:
    """Mark all matching inbox emails as read or unread."""

    # Find emails that need updating
    email_ids = dal.find_inbox_email_ids_for_mark(
        user_id,
        read,
        mailbox_id,
    )

    # Update emails if any matching IDs exist
    if email_ids:
        result = dal.update_emails(
            user_id,
            email_ids,
            {"read": read},
        )

    else:
        result = {
            "processed": 0
        }

    return {
        "marked": result["processed"],
        "failed": 0,
    }


# --------------------------------------------------
# Delete One Reply from an Email Thread
# --------------------------------------------------

def delete_thread_message(
    user_id: str,
    email_id: str,
    kind: str,
    index: int,
) -> dict | None:
    """Remove one reply from thread_replies or sent_replies."""

    # Find the email
    doc = dal.find_email(
        user_id,
        email_id,
    )

    # Get the selected reply list
    replies = list(
        (doc or {}).get(kind) or []
    )

    # Check whether the email exists
    if not doc:
        return None

    # Validate reply index
    if not 0 <= index < len(replies):
        return None

    # Remove the selected reply
    replies.pop(index)

    # Save updated reply list
    dal.remove_thread_reply(
        email_id,
        kind,
        replies,
    )

    # Return the updated email
    updated_email = get_email(
        user_id,
        email_id,
    )

    return updated_email


def delete_thread_reply(user_id: str, email_id: str, reply_index: int):
    return delete_thread_message(user_id, email_id, "thread_replies", reply_index)


def delete_sent_reply(user_id: str, email_id: str, reply_index: int):
    return delete_thread_message(user_id, email_id, "sent_replies", reply_index)
