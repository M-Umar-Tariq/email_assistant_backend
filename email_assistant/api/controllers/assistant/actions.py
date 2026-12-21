"""Execute email, calendar, mailbox, and settings actions proposed by the assistant."""

import logging
import re
from datetime import datetime, timedelta, timezone

from api.controllers.assistant import dal
from api.controllers.calendar import dal as calendar_dal
from api.controllers.calendar import services as calendar_services
from api.controllers.feedback import services as feedback_services
from api.controllers.mail import services as inbox
from api.controllers.mailboxes import services as mailboxes_services
from api.controllers.mailboxes.services import default_mailbox, find_mailbox
from api.controllers.calendar import services as meeting_suggestions
from api.controllers.mail import sending as outbox
from api.controllers.settings import services as settings_services
from api.controllers.settings.services import get_user_preferences_prompt

from api.controllers.mail import store
from api.controllers.mail.queries import INBOX, folder_clauses, received_in_range
from api.controllers.mail.sender_match import (
    sender_clauses_from_tokens,
    sender_filter_clause,
)
from api.controllers.assistant.llm import chat
from api.prompts import PREFERENCES_NOTE, REPLY_DRAFT_PROMPT
from api.controllers.assistant.action_binding import enrich_action_for_execute
from api.controllers.assistant.vector_store import search_emails
from api.controllers.mailboxes import sync as mail_sync
from database.db import email_metadata_col


logger = logging.getLogger(__name__)


# --------------------------------------------------
# Constants
# --------------------------------------------------

MAX_RETURNED_IDS = 500

DEFAULT_ACTION_LIMIT = 10
MAX_ACTION_LIMIT = 50

REPLY_CONTEXT_CHARS = 2000
DEFAULT_SNOOZE_HOURS = 24


# --------------------------------------------------
# Custom Exception
# --------------------------------------------------

class ActionError(Exception):
    pass


# --------------------------------------------------
# Clean Email ID
# --------------------------------------------------

def _clean_id(value) -> str:
    return str(value or "").strip().strip("`'\" ")


# --------------------------------------------------
# Convert Value to Boolean
# --------------------------------------------------

def _as_bool(value) -> bool | None:

    if isinstance(value, bool):
        return value

    if isinstance(value, str):
        if value.lower() in ("true", "false"):
            return value.lower() == "true"

    return None


# --------------------------------------------------
# Parse Date and Time
# --------------------------------------------------

def _parse_datetime(value) -> datetime | None:

    try:
        if value:
            parsed = datetime.fromisoformat(
                str(value).replace("Z", "+00:00")
            )
        else:
            parsed = None

    except ValueError:
        return None

    if parsed is None or parsed.tzinfo:
        return parsed

    return parsed.replace(tzinfo=timezone.utc)


# --------------------------------------------------
# Get Safe Text from Action
# --------------------------------------------------

def _text(action: dict, *keys: str) -> str:
    """Extract plain text from an action for safe database filtering."""

    for key in keys:
        value = action.get(key)

        if isinstance(value, (str, int, float)):
            text = str(value).strip()

            if text:
                return text

    return ""


# --------------------------------------------------
# Build Email Filter Conditions
# --------------------------------------------------

def _filter_clauses(action: dict) -> list[dict]:

    clauses = []

    senders = action.get("senders")
    if isinstance(senders, list) and senders:
        sender_parts = sender_clauses_from_tokens(
            [str(value).strip() for value in senders if str(value).strip()],
        )
        if sender_parts:
            clauses.append({"$or": sender_parts})
    else:
        sender = _text(action, "from_email")
        sender_clause = sender_filter_clause(sender)
        if sender_clause:
            clauses.append(sender_clause)

    # Filter by subject
    subject = _text(action, "subject")

    if subject:
        clauses.append({
            "subject": {
                "$regex": re.escape(subject),
                "$options": "i",
            }
        })

    # Filter by keywords
    keywords = _text(action, "keywords").split()

    for word in keywords:
        pattern = {
            "$regex": re.escape(word),
            "$options": "i",
        }

        clauses.append({
            "$or": [
                {"subject": pattern},
                {"preview": pattern},
                {"from_name": pattern},
                {"body_text": pattern},
            ]
        })

    # Filter by read/unread status
    read = _as_bool(action.get("read"))

    if read is None and action.get("unread_only"):
        read = False

    if read is not None:
        clauses.append({
            "read": read
        })

    # Filter by starred status
    starred = _as_bool(action.get("starred"))

    if starred is not None:
        clauses.append({
            "starred": starred
        })

    # Filter by label
    label = _text(
        action,
        "label_name",
        "label",
    )

    if label:
        clauses.append({
            "labels": {
                "$regex": f"^{re.escape(label)}$",
                "$options": "i",
            }
        })

    # Filter by date range
    date_from = _parse_datetime(
        action.get("date_from")
    )

    date_to = _parse_datetime(
        action.get("date_to")
    )

    date_clause = received_in_range(date_from, date_to)
    if date_clause:
        clauses.append(date_clause)

    return clauses


# --------------------------------------------------
# Whole-folder queries (e.g. restore everything in Trash)
# --------------------------------------------------

def _allows_whole_folder_query(action: dict, folder: str) -> bool:
    if _filter_clauses(action):
        return False
    if action.get("email_id") or action.get("email_ids"):
        return False
    if action.get("type") == "restore_to_inbox" and folder in (
        "trash",
        "archive",
        "spam",
    ):
        return True
    return False


def _primary_search_folder(action: dict) -> str:
    folder = _text(action, "folder") or "inbox"
    if action.get("type") == "restore_to_inbox" and folder == "inbox":
        return "trash"
    return folder


# --------------------------------------------------
# Find Email IDs Using Filters
# --------------------------------------------------

def _query_ids(
    user_id: str,
    action: dict,
    extra: list[dict],
    allow_unfiltered: bool = False,
) -> list[str]:

    # Combine filters
    filters = _filter_clauses(action) + extra

    # Get folder and mailbox
    folder = _text(action, "folder") or "inbox"
    mailbox_id = _text(action, "mailbox_id") or None

    # Parse result limit
    try:
        limit = int(action.get("limit") or 0)

    except (TypeError, ValueError):
        limit = 0

    # Query matching email IDs
    return dal.query_ids(
        user_id,
        folder,
        mailbox_id,
        filters,
        limit=limit,
        allow_unfiltered=allow_unfiltered,
    )


# --------------------------------------------------
# Find Target Email IDs
# --------------------------------------------------

def target_ids(
    user_id: str,
    action: dict,
    fallback_folders: tuple[str, ...] = (),
) -> list[str]:
    """Use explicit email IDs first, otherwise search with filters."""

    # Get explicitly provided email IDs
    explicit = [
        _clean_id(email_id)
        for email_id in action.get("email_ids") or []
        if _clean_id(email_id)
    ]

    # Add single email ID
    if action.get("email_id"):
        explicit.append(
            _clean_id(action["email_id"])
        )

    # Check which IDs exist for this user
    if explicit:
        unique_ids = list(dict.fromkeys(explicit))

        found = dal.existing_ids(
            user_id,
            unique_ids,
        )

        if found:
            return found

    search_folder = _primary_search_folder(action)
    search_action = {**action, "folder": search_folder}
    ids = _query_ids(
        user_id,
        search_action,
        [],
        allow_unfiltered=_allows_whole_folder_query(action, search_folder),
    )
    if ids:
        return ids

    # Optionally check fallback folders (e.g. trash, archive, spam)
    for folder in fallback_folders:
        if folder == search_folder:
            continue
        alt_action = {**action, "folder": folder}
        ids = _query_ids(
            user_id,
            alt_action,
            [],
            allow_unfiltered=_allows_whole_folder_query(action, folder),
        )
        if ids:
            return ids

    return []


# --------------------------------------------------
# Get One Target Email ID
# --------------------------------------------------

def _single_id(
    user_id: str,
    action: dict,
    fallback_folders: tuple[str, ...] = (),
) -> str:

    ids = target_ids(user_id, action, fallback_folders=fallback_folders)

    if not ids:
        raise ActionError(
            "No matching email found. Mention the email, its sender or its subject."
        )

    return ids[0]


# --------------------------------------------------
# Validate Email Reply Target
# --------------------------------------------------

def _reply_target(
    user_id: str,
    action: dict,
) -> dict:
    """Require a specific email, sender, or subject before replying."""

    if not (
        action.get("email_id")
        or action.get("email_ids")
        or action.get("from_email")
        or action.get("subject")
    ):
        raise ActionError(
            "Tell me which email to reply to (or who sent it)."
        )

    # Fetch selected email
    email_id = _single_id(user_id, action)

    email = dal.find_email(
        user_id,
        email_id,
    )

    if not email:
        raise ActionError("Email not found.")

    # Verify sender address if explicitly claimed as an email address
    sender = (
        email.get("from_email") or ""
    ).lower()

    claimed = (
        action.get("from_email") or ""
    ).strip().lower()

    if claimed and "@" in claimed and claimed != sender:
        raise ActionError(
            f"Safety check: that email is from {sender}, not {claimed}. Nothing was sent."
        )

    return email


# --------------------------------------------------
# Convert Addresses to List
# --------------------------------------------------

def _addresses(value) -> list[str]:

    if isinstance(value, str):
        values = [part.strip() for part in value.split(",") if part.strip()]
    else:
        values = value or []

    addresses = []

    for item in values:
        address = str(item).strip()

        if address:
            addresses.append(address)

    return addresses


# --------------------------------------------------
# Email Body Cleaning Patterns
# --------------------------------------------------

_FENCE = re.compile(
    r"^```[a-zA-Z]*\s*|\s*```$",
    re.MULTILINE,
)

_PREAMBLE = re.compile(
    r"^(?:here(?:'s| is)?|sure|of course|certainly|below is)[^\n]*(?:draft|reply|response|email)[^\n]*\n+",
    re.IGNORECASE,
)


# --------------------------------------------------
# Clean Generated Email Body
# --------------------------------------------------

def clean_body(text: str) -> str:
    """Remove code fences and introductory text from generated emails."""

    cleaned = _FENCE.sub(
        "",
        (text or "").strip(),
    ).strip()

    cleaned = _PREAMBLE.sub(
        "",
        cleaned,
        count=1,
    ).strip()

    if (
        len(cleaned) > 2
        and cleaned[0] == cleaned[-1] == '"'
    ):
        cleaned = cleaned[1:-1].strip()

    return cleaned


# --------------------------------------------------
# Generate AI Reply Draft
# --------------------------------------------------

def _draft_reply_text(
    user_id: str,
    email: dict,
    instructions: str,
) -> str:

    system_prompt = REPLY_DRAFT_PROMPT
    preferences = get_user_preferences_prompt(user_id)
    if preferences:
        system_prompt += PREFERENCES_NOTE.format(preferences=preferences)

    sender_name = email.get("from_name", "")
    sender_email = email.get("from_email", "")
    subject = email.get("subject", "")

    original_body = (
        email.get("body_text") or ""
    )[:REPLY_CONTEXT_CHARS]

    reply_instructions = (
        instructions or "Write a helpful reply"
    )

    user_message = (
        f"Original email from {sender_name} <{sender_email}>\n"
        f"Subject: {subject}\n\n"
        f"{original_body}\n\n"
        f"Instructions: {reply_instructions}"
    )

    generated_reply = chat(
        system_prompt=system_prompt,
        user_message=user_message,
        temperature=0.6,
    )

    return clean_body(generated_reply)


# --------------------------------------------------
# Get Action Email Limit
# --------------------------------------------------

def _action_limit(action: dict) -> int:
    """Limit the number of emails an action can process."""

    try:
        limit = int(
            action.get("limit") or DEFAULT_ACTION_LIMIT
        )
    except (TypeError, ValueError):
        limit = DEFAULT_ACTION_LIMIT

    return max(
        1,
        min(limit, MAX_ACTION_LIMIT),
    )


# --------------------------------------------------
# Determine Mailbox ID
# --------------------------------------------------

def _mailbox_id(
    user_id: str,
    action: dict,
    email: dict | None = None,
) -> str:

    if action.get("mailbox_id"):
        return action["mailbox_id"]

    if email:
        return email["mailbox_id"]

    mailbox = default_mailbox(user_id)

    if not mailbox:
        raise ActionError(
            "Add a mailbox first."
        )

    return str(mailbox["_id"])


# --------------------------------------------------
# Execute Outbox Operation
# --------------------------------------------------

def _send(operation, *args) -> None:

    try:
        operation(*args)

    except outbox.SendError as exc:
        raise ActionError(str(exc))


# --------------------------------------------------
# Format Bulk Action Result
# --------------------------------------------------

def _bulk_result(
    details: str,
    ids: list[str],
    processed: int,
    scope: str | None = None,
) -> dict:

    result = {
        "details": details,
        "marked": processed,
        "failed": len(ids) - processed,
    }

    if scope:
        result["scope"] = scope

    if len(ids) <= MAX_RETURNED_IDS:
        result["email_ids"] = ids

    return result


# --------------------------------------------------
# Require Matching Email IDs
# --------------------------------------------------

def _require(ids: list[str]) -> list[str]:

    if not ids:
        raise ActionError(
            "No matching emails found."
        )

    return ids


# ==================================================
# ACTION EXECUTORS
# ==================================================


# --------------------------------------------------
# Read Emails
# --------------------------------------------------

def _read_emails(user_id, action):

    filters = {
        "mailbox_id": action.get("mailbox_id"),
        "folder": action.get("folder"),
        "unread_only": bool(action.get("unread_only")),
        "from_email": action.get("from_email"),
        "subject": action.get("subject"),
        "keywords": action.get("keywords"),
        "date_from": _parse_datetime(
            action.get("date_from")
        ),
        "date_to": _parse_datetime(
            action.get("date_to")
        ),
    }

    result = inbox.list_emails(
        user_id,
        filters,
        limit=_action_limit(action),
    )

    emails = result["emails"]

    return {
        "details": f"Fetched {len(emails)} emails",
        "emails": emails,
    }


# --------------------------------------------------
# Get Follow-Ups (Unanswered Incoming Emails)
# --------------------------------------------------

def _get_follow_ups(user_id, action):

    try:
        days = max(0, int(action.get("days") if action.get("days") is not None else 1))
    except (TypeError, ValueError):
        days = 1

    limit = _action_limit(action)
    cutoff = datetime.now(timezone.utc) - timedelta(days=days)

    clauses = folder_clauses(user_id, "inbox", action.get("mailbox_id"))
    clauses.append({"replied_at": None})
    if days > 0:
        clauses.append({"date": {"$lte": cutoff}})

    docs = list(
        email_metadata_col()
        .find({"$and": clauses}, {"thread_replies.body_html": 0})
        .sort("date", -1)
        .limit(limit)
    )

    # Fall back to any unanswered inbox emails if none older than cutoff
    if not docs and days > 0:
        base_clauses = folder_clauses(user_id, "inbox", action.get("mailbox_id"))
        base_clauses.append({"replied_at": None})
        docs = list(
            email_metadata_col()
            .find({"$and": base_clauses}, {"thread_replies.body_html": 0})
            .sort("date", -1)
            .limit(limit)
        )

    emails = [
        {
            "id": str(doc["_id"]),
            "subject": doc.get("subject", ""),
            "from_name": doc.get("from_name", ""),
            "from_email": doc.get("from_email", ""),
            "preview": doc.get("preview", ""),
            "read": bool(doc.get("read")),
        }
        for doc in docs
    ]

    return {
        "details": f"Found {len(emails)} email(s) awaiting your reply",
        "emails": emails,
    }


# --------------------------------------------------
# Open Email
# --------------------------------------------------

def _open(user_id, email_id, details):

    dal.update_emails(
        user_id,
        [email_id],
        {"read": True},
    )

    email = inbox.get_email(
        user_id,
        email_id,
    )

    return {
        "details": details,
        "email": email,
    }


def _open_email(user_id, action):

    email_id = _single_id(
        user_id,
        action,
    )

    return _open(
        user_id,
        email_id,
        "Opened email",
    )


# --------------------------------------------------
# Open Latest Email
# --------------------------------------------------

def _open_latest_email(user_id, action):

    search_action = {
        **action,
        "limit": 1,
    }

    ids = _query_ids(
        user_id,
        search_action,
        [],
        allow_unfiltered=True,
    )

    ids = _require(ids)

    return _open(
        user_id,
        ids[0],
        "Opened latest email",
    )


# --------------------------------------------------
# Search Emails
# --------------------------------------------------

def _search(user_id, action):

    query = str(
        action.get("query")
        or action.get("keywords")
        or ""
    ).strip()

    if not query:
        raise ActionError(
            "What should I search for?"
        )

    found = search_emails(
        user_id,
        query,
        action.get("mailbox_id"),
        limit=_action_limit(action),
    )

    return {
        "details": f"Found {len(found)} emails",
        "emails": found,
    }


# --------------------------------------------------
# Prepare Email Draft
# --------------------------------------------------

def _draft_email(user_id, action):

    draft = {
        "to": _addresses(action.get("to")),
        "cc": _addresses(action.get("cc")),
        "subject": action.get("subject") or "",
        "body": clean_body(action.get("body") or ""),
        "mailbox_id": _mailbox_id(user_id, action),
        "status": "draft",
    }

    return {
        "details": "Draft prepared",
        "draft": draft,
    }


# --------------------------------------------------
# Send New Email
# --------------------------------------------------

def _send_email(user_id, action):

    to = _addresses(action.get("to"))

    body = clean_body(
        action.get("body") or ""
    )

    if not to or not body:
        raise ActionError(
            "A recipient and a message body are required."
        )

    email_data = {
        "mailbox_id": _mailbox_id(user_id, action),
        "to": to,
        "cc": _addresses(action.get("cc")),
        "subject": str(
            action.get("subject") or ""
        ).strip(),
        "body": body,
    }

    _send(
        outbox.send_email,
        user_id,
        email_data,
    )

    return {
        "details": f"Email sent to {', '.join(to)}"
    }


# --------------------------------------------------
# Draft Reply
# --------------------------------------------------

def _draft_reply(user_id, action):

    ids = target_ids(user_id, action)
    if not ids:
        # Fall back to latest inbox email if no target filter was specified
        ids = _query_ids(user_id, {"limit": 1}, [], allow_unfiltered=True)

    ids = _require(ids)
    email_id = ids[0]

    email = dal.find_email(
        user_id,
        email_id,
    )

    draft = _draft_reply_text(
        user_id,
        email,
        action.get("instructions") or "",
    )

    return {
        "details": draft,
        "draft": draft,
    }


# --------------------------------------------------
# Get Reply-All Recipients
# --------------------------------------------------

def _reply_all_recipients(
    user_id: str,
    email: dict,
    mailbox_id: str,
) -> list[str]:
    """Include original sender and To/Cc, excluding own mailbox."""

    mailbox = find_mailbox(
        user_id,
        mailbox_id,
    ) or {}

    candidates = [
        email.get("from_email", "")
    ]

    original_recipients = (
        (email.get("to") or [])
        + (email.get("cc") or [])
    )

    for person in original_recipients:
        if isinstance(person, dict):
            candidates.append(
                person.get("email", "")
            )

    seen = {
        (mailbox.get("email") or "").lower()
    }

    recipients = []

    for address in candidates:
        if address and address.lower() not in seen:
            seen.add(address.lower())
            recipients.append(address)

    return recipients


# --------------------------------------------------
# Send Reply
# --------------------------------------------------

def _send_reply(
    user_id,
    action,
    reply_all=False,
):

    email = _reply_target(
        user_id,
        action,
    )

    mailbox_id = _mailbox_id(
        user_id,
        action,
        email,
    )

    if reply_all:
        to = _reply_all_recipients(
            user_id,
            email,
            mailbox_id,
        )

    else:
        to = [
            email.get("from_email", "")
        ]

        override = [
            address.lower()
            for address in _addresses(action.get("to"))
        ]

        if override and to[0].lower() not in override:
            raise ActionError(
                "A reply goes to the original sender; use send_email for someone else."
            )

    body = clean_body(
        action.get("body") or ""
    )

    if not body:
        body = _draft_reply_text(
            user_id,
            email,
            action.get("instructions") or "",
        )

    reply_data = {
        "mailbox_id": mailbox_id,
        "to": to,
        "cc": _addresses(action.get("cc")),
        "subject": str(
            action.get("subject") or ""
        ).strip(),
        "body": body,
    }

    _send(
        outbox.reply_email,
        user_id,
        email["_id"],
        reply_data,
    )

    return {
        "details": f"Reply sent to {', '.join(to)}"
    }


# --------------------------------------------------
# Reply All
# --------------------------------------------------

def _reply_all(user_id, action):

    return _send_reply(
        user_id,
        action,
        reply_all=True,
    )


# --------------------------------------------------
# Forward Email
# --------------------------------------------------

def _forward(user_id, action):

    email_id = _single_id(
        user_id,
        action,
        fallback_folders=("sent", "archive"),
    )

    to = _addresses(
        action.get("to")
    )

    if not to:
        raise ActionError(
            "Who should I forward it to?"
        )

    forward_data = {
        "mailbox_id": action.get("mailbox_id"),
        "to": to,
        "cc": _addresses(action.get("cc")),
        "subject": str(
            action.get("subject") or ""
        ).strip(),
        "body": clean_body(action.get("body") or ""),
    }

    _send(
        outbox.forward_email,
        user_id,
        email_id,
        forward_data,
    )

    return {
        "details": f"Forwarded to {', '.join(to)}"
    }


# --------------------------------------------------
# Move Emails (Trash / Archive / Spam / Restore)
# --------------------------------------------------

def _mover(
    action_name: str,
    verb: str,
    fallback_folders: tuple[str, ...] = (),
):

    def run(user_id, action):

        # If delete_email has permanent=True, run permanent deletion
        if action_name == "trash" and _as_bool(action.get("permanent")) is True:
            return _permanent_delete(user_id, action)

        ids = _require(
            target_ids(user_id, action, fallback_folders=fallback_folders)
        )

        result = dal.move_emails(
            user_id,
            ids,
            action_name,
        )

        processed = result["processed"]

        return _bulk_result(
            f"{verb} {processed} email(s)",
            ids,
            processed,
        )

    return run


# --------------------------------------------------
# Permanent Delete Emails
# --------------------------------------------------

def _permanent_delete(user_id, action):

    ids = _require(
        target_ids(
            user_id,
            action,
            fallback_folders=("trash", "spam", "archive", "sent"),
        )
    )

    result = store.delete_emails(
        user_id,
        ids,
    )

    processed = result["processed"]

    return _bulk_result(
        f"Permanently deleted {processed} email(s)",
        ids,
        processed,
    )


# --------------------------------------------------
# Empty Trash Folder
# --------------------------------------------------

def _empty_trash(user_id, action):

    trash_action = {
        "mailbox_id": action.get("mailbox_id"),
        "folder": "trash",
        "limit": 0,
    }

    ids = _query_ids(
        user_id,
        trash_action,
        [],
        allow_unfiltered=True,
    )

    if not ids:
        return {
            "details": "Trash is already empty",
            "marked": 0,
            "failed": 0,
            "scope": "empty_trash",
        }

    result = store.delete_emails(user_id, ids)
    processed = result["processed"]

    return _bulk_result(
        f"Emptied trash ({processed} email(s) permanently deleted)",
        ids,
        processed,
        "empty_trash",
    )


# --------------------------------------------------
# Archive All Read Emails
# --------------------------------------------------

def _archive_all_read(user_id, action):

    search_action = {
        "mailbox_id": action.get("mailbox_id"),
        "limit": action.get("limit"),
    }

    ids = _query_ids(
        user_id,
        search_action,
        [{"read": True}],
        allow_unfiltered=True,
    )

    if not ids:
        return {
            "details": "No read emails to archive in the inbox",
            "marked": 0,
            "failed": 0,
            "scope": "archive_all_read",
        }

    result = dal.move_emails(user_id, ids, "archive")
    processed = result["processed"]

    return _bulk_result(
        f"Archived {processed} read email(s)",
        ids,
        processed,
        "archive_all_read",
    )


# --------------------------------------------------
# Update Email Flags (Read / Starred)
# --------------------------------------------------

def _flagger(
    field: str,
    value: bool,
    verb: str,
):

    def run(user_id, action):

        ids = _require(
            target_ids(user_id, action)
        )

        result = dal.update_emails(
            user_id,
            ids,
            {field: value},
        )

        processed = result["processed"]

        return _bulk_result(
            f"{verb} {processed} email(s)",
            ids,
            processed,
        )

    return run


# --------------------------------------------------
# Set Email Priority
# --------------------------------------------------

def _set_priority(user_id, action):

    priority = str(action.get("priority") or "").strip().lower()
    if priority not in ("high", "medium", "low"):
        raise ActionError("Priority must be 'high', 'medium', or 'low'.")

    ids = _require(target_ids(user_id, action))

    result = dal.update_emails(
        user_id,
        ids,
        {"priority": priority},
    )
    processed = result["processed"]

    return _bulk_result(
        f"Set priority to {priority} on {processed} email(s)",
        ids,
        processed,
    )


# --------------------------------------------------
# Add or Remove Labels on Emails
# --------------------------------------------------

def _extract_labels(action: dict) -> list[str]:
    raw = action.get("labels")
    if isinstance(raw, str):
        items = [part.strip() for part in raw.split(",") if part.strip()]
    elif isinstance(raw, list):
        items = [str(item).strip() for item in raw if str(item).strip()]
    else:
        single = _text(action, "label", "label_name")
        items = [single] if single else []
    return items


def _add_label(user_id, action):

    labels = _extract_labels(action)
    if not labels:
        raise ActionError("Specify at least one label to add.")

    # Do not filter by the label being added
    target_action = {k: v for k, v in action.items() if k not in ("label", "label_name", "labels")}
    ids = _require(target_ids(user_id, target_action))

    email_metadata_col().update_many(
        {"_id": {"$in": ids}, "user_id": user_id},
        {"$addToSet": {"labels": {"$each": labels}}},
    )

    return _bulk_result(
        f"Added label(s) {', '.join(labels)} to {len(ids)} email(s)",
        ids,
        len(ids),
    )


def _remove_label(user_id, action):

    labels = _extract_labels(action)
    if not labels:
        raise ActionError("Specify at least one label to remove.")

    target_action = {k: v for k, v in action.items() if k not in ("label", "label_name", "labels")}
    ids = target_ids(user_id, target_action)
    if not ids:
        # Also allow finding emails that currently have that label
        ids = _require(target_ids(user_id, {**target_action, "label": labels[0]}))

    email_metadata_col().update_many(
        {"_id": {"$in": ids}, "user_id": user_id},
        {"$pull": {"labels": {"$in": labels}}},
    )

    return _bulk_result(
        f"Removed label(s) {', '.join(labels)} from {len(ids)} email(s)",
        ids,
        len(ids),
    )


# --------------------------------------------------
# Update Whole Inbox
# --------------------------------------------------

def _whole_inbox(
    field: str,
    value: bool,
    only_when: dict | None,
    verb: str,
    scope: str,
):

    def run(user_id, action):

        extra = [only_when] if only_when else []

        search_action = {
            "mailbox_id": action.get("mailbox_id"),
            "limit": action.get("limit"),
        }

        ids = _query_ids(
            user_id,
            search_action,
            extra,
            allow_unfiltered=True,
        )

        if not ids:
            return {
                "details": "Nothing to change in the inbox",
                "marked": 0,
                "failed": 0,
                "scope": scope,
            }

        result = dal.update_emails(
            user_id,
            ids,
            {field: value},
        )

        processed = result["processed"]

        return _bulk_result(
            f"{verb} {processed} inbox email(s)",
            ids,
            processed,
            scope,
        )

    return run


# --------------------------------------------------
# Snooze & Unsnooze Emails
# --------------------------------------------------

def _snooze(user_id, action):

    ids = _require(
        target_ids(user_id, action)
    )

    try:
        hours = max(
            1,
            int(action.get("hours") or DEFAULT_SNOOZE_HOURS),
        )

    except (TypeError, ValueError):
        hours = 24

    result = dal.snooze_emails(
        user_id,
        ids,
        hours,
    )

    processed = result["processed"]

    return _bulk_result(
        f"Snoozed {processed} email(s) for {hours} hours",
        ids,
        processed,
    )


def _unsnooze(user_id, action):

    ids = target_ids(user_id, action, fallback_folders=("snoozed",))
    if not ids:
        ids = _query_ids(
            user_id,
            {**action, "folder": "snoozed"},
            [],
            allow_unfiltered=True,
        )

    ids = _require(ids)

    result = dal.update_emails(
        user_id,
        ids,
        {"snoozed_until": None, "state": INBOX},
    )

    processed = result["processed"]

    return _bulk_result(
        f"Unsnoozed {processed} email(s) back to inbox",
        ids,
        processed,
    )


# --------------------------------------------------
# Calendar & Meetings Executors
# --------------------------------------------------

def _find_meeting_id(user_id: str, action: dict) -> tuple[str, str]:
    meeting_id = _clean_id(action.get("meeting_id"))
    if meeting_id:
        existing = calendar_dal.find_meeting_by_id(meeting_id, user_id=user_id)
        if existing:
            return str(existing["_id"]), existing.get("title", "Meeting")

    title_query = (
        str(action.get("current_title") or action.get("title") or "").strip()
    )
    meetings = calendar_services.list_meetings(user_id, None, None)
    if title_query:
        lower_q = title_query.lower()
        for m in meetings:
            if lower_q in (m.get("title") or "").lower():
                return m["id"], m.get("title", "Meeting")

    if len(meetings) == 1 and not title_query:
        return meetings[0]["id"], meetings[0].get("title", "Meeting")

    raise ActionError("Could not find a matching meeting on your calendar.")


def _create_meeting(user_id, action):

    title = str(action.get("title") or "Meeting").strip()
    start_dt = _parse_datetime(action.get("start"))
    if not start_dt:
        raise ActionError("A valid ISO-8601 start time is required to schedule a meeting.")

    end_dt = _parse_datetime(action.get("end"))
    if not end_dt or end_dt <= start_dt:
        end_dt = start_dt + timedelta(hours=1)

    meeting_data = {
        "title": title,
        "start": start_dt.isoformat(),
        "end": end_dt.isoformat(),
        "location": action.get("location"),
        "meeting_link": action.get("meeting_link"),
        "attendees": _addresses(action.get("attendees")),
        "notes": action.get("notes") or "",
        "mailbox_id": action.get("mailbox_id"),
    }

    meeting, overlaps = calendar_services.create_meeting(user_id, meeting_data)
    if not meeting:
        raise ActionError("Could not create meeting with the provided times.")

    conflict_note = f" (Note: overlaps with {', '.join(overlaps)})" if overlaps else ""
    return {
        "details": f"Scheduled '{meeting['title']}' for {start_dt.strftime('%b %d, %Y %I:%M %p')}{conflict_note}",
        "meeting": meeting,
    }


def _update_meeting(user_id, action):

    meeting_id, old_title = _find_meeting_id(user_id, action)

    updates = {}
    for field in ("title", "location", "meeting_link", "notes", "start", "end"):
        if action.get(field) is not None and str(action.get(field)).strip() != "":
            updates[field] = action[field]

    if action.get("attendees") is not None:
        updates["attendees"] = _addresses(action.get("attendees"))

    updated, error = calendar_services.update_meeting(user_id, meeting_id, updates)
    if error or not updated:
        raise ActionError(error or "Failed to update meeting.")

    return {
        "details": f"Updated meeting '{updated.get('title') or old_title}'",
        "meeting": updated,
    }


def _delete_meeting(user_id, action):

    meeting_id, title = _find_meeting_id(user_id, action)
    deleted = calendar_services.delete_meeting(user_id, meeting_id)
    if not deleted:
        raise ActionError("Meeting could not be deleted.")

    return {
        "details": f"Cancelled and removed meeting '{title}' from calendar",
    }


def _add_email_meeting_to_calendar(user_id, action):

    ids = target_ids(user_id, action)
    email_id = ids[0] if ids else None

    if not email_id:
        pending = meeting_suggestions.list_emails_with_meetings(
            user_id,
            action.get("mailbox_id"),
            status="pending",
        )
        pending_emails = pending.get("emails") or []
        if pending_emails:
            email_id = pending_emails[0].get("id") or pending_emails[0].get("_id")

    if not email_id:
        raise ActionError("No email with a detected meeting invitation was found.")

    added = meeting_suggestions.add_to_calendar(user_id, email_id)
    if not added:
        raise ActionError("That email does not contain a detected meeting invitation.")

    meeting = added.get("meeting") or {}
    return {
        "details": f"Added '{meeting.get('title', 'Meeting')}' to your calendar",
        "meeting": meeting,
    }


def _dismiss_meeting_suggestion(user_id, action):

    ids = target_ids(user_id, action)
    email_id = ids[0] if ids else None

    if not email_id:
        pending = meeting_suggestions.list_emails_with_meetings(
            user_id,
            action.get("mailbox_id"),
            status="pending",
        )
        pending_emails = pending.get("emails") or []
        if pending_emails:
            email_id = pending_emails[0].get("id") or pending_emails[0].get("_id")

    if not email_id:
        raise ActionError("No pending meeting suggestion found to dismiss.")

    dismissed = meeting_suggestions.dismiss(user_id, email_id)
    if not dismissed:
        raise ActionError("Could not dismiss meeting suggestion.")

    return {
        "details": "Dismissed meeting suggestion",
    }


# --------------------------------------------------
# Mailbox Sync & AI Relabeling Executors
# --------------------------------------------------

def _sync_mailboxes(user_id, action):

    target_mb = action.get("mailbox_id")
    if target_mb:
        mail_sync.sync_mailbox(user_id, target_mb)
        return {
            "details": "Synchronized selected mailbox",
        }

    mailboxes = mailboxes_services.list_mailboxes(user_id)
    if not mailboxes:
        raise ActionError("No connected mailboxes found to sync.")

    synced_names = []
    for mb in mailboxes:
        try:
            mail_sync.sync_mailbox(user_id, mb["id"])
            synced_names.append(mb.get("email") or mb.get("name") or mb["id"])
        except Exception as exc:
            logger.warning("Sync failed for mailbox %s: %s", mb["id"], exc)

    return {
        "details": f"Synchronized {len(synced_names)} mailbox(es): {', '.join(synced_names)}",
    }


def _relabel_inbox(user_id, _action):

    result = settings_services.trigger_relabel(user_id)
    count = result.get("emails_queued", 0)
    return {
        "details": f"Started AI classification and relabeling for {count} inbox email(s)",
    }


# --------------------------------------------------
# Settings, Label Rules & Feedback Executors
# --------------------------------------------------

def _update_settings(user_id, action):

    allowed_bools = (
        "daily_briefing",
        "critical_alerts",
        "ai_suggestions",
        "auto_labeling",
        "thread_summaries",
    )
    allowed_strings = (
        "occupation",
        "important_emails_notes",
        "draft_style_notes",
    )

    updates = {}

    for key in allowed_bools:
        val = _as_bool(action.get(key))
        if val is not None:
            updates[key] = val

    for key in allowed_strings:
        if action.get(key) is not None:
            updates[key] = str(action[key]).strip()

    if action.get("auto_sync_minutes") is not None:
        try:
            minutes = int(action["auto_sync_minutes"])
            if minutes in settings_services.AUTO_SYNC_CHOICES:
                updates["auto_sync_minutes"] = minutes
            else:
                # Snap to nearest valid choice
                nearest = min(
                    settings_services.AUTO_SYNC_CHOICES,
                    key=lambda x: abs(x - minutes),
                )
                updates["auto_sync_minutes"] = nearest
        except (TypeError, ValueError):
            pass

    if not updates:
        raise ActionError("No valid setting updates were provided.")

    updated = settings_services.update_settings(user_id, updates)
    summary_parts = [f"{k.replace('_', ' ')}={v}" for k, v in updates.items()]

    return {
        "details": f"Updated settings ({', '.join(summary_parts)})",
        "settings": updated,
    }


def _create_label_rule(user_id, action):

    name = str(action.get("name") or "").strip()
    instruction = str(action.get("instruction") or "").strip()
    color = str(action.get("color") or "#3b82f6").strip()

    if not name or not instruction:
        raise ActionError("Both a label name and an instruction are required.")

    current = settings_services.get_settings(user_id)
    rules = list(current.get("ai_label_rules") or [])

    # Replace existing rule with same name or append new one
    updated_rules = [r for r in rules if (r.get("name") or "").lower() != name.lower()]
    updated_rules.append({
        "name": name,
        "instruction": instruction,
        "color": color,
    })

    settings_services.update_settings(
        user_id,
        {"ai_label_rules": updated_rules, "auto_labeling": True},
    )

    return {
        "details": f"Created AI auto-label rule '{name}' ({instruction})",
    }


def _delete_label_rule(user_id, action):

    name = str(action.get("name") or "").strip()
    if not name:
        raise ActionError("Specify the name of the label rule to delete.")

    current = settings_services.get_settings(user_id)
    rules = list(current.get("ai_label_rules") or [])
    updated_rules = [r for r in rules if (r.get("name") or "").lower() != name.lower()]

    if len(updated_rules) == len(rules):
        raise ActionError(f"No label rule named '{name}' was found.")

    settings_services.update_settings(
        user_id,
        {"ai_label_rules": updated_rules},
    )

    return {
        "details": f"Deleted AI auto-label rule '{name}'",
    }


def _submit_feedback(user_id, action):

    message = str(action.get("message") or "").strip()
    category = str(action.get("category") or "general").strip().lower()

    if not message:
        raise ActionError("Feedback message cannot be empty.")

    res = feedback_services.submit_feedback(user_id, message, category)
    if not res:
        raise ActionError("Could not submit feedback.")

    return {
        "details": f"Submitted {category} feedback: '{message[:80]}'",
    }


# ==================================================
# ACTION REGISTRY
# ==================================================

_EXECUTORS = {

    # Read, open, search & follow-ups
    "read_emails": _read_emails,
    "open_email": _open_email,
    "open_latest_email": _open_latest_email,
    "search_emails": _search,
    "get_follow_ups": _get_follow_ups,

    # Compose, reply & forward
    "send_email": _send_email,
    "draft_email": _draft_email,
    "draft_reply": _draft_reply,
    "send_reply": _send_reply,
    "reply_all": _reply_all,
    "forward_email": _forward,

    # Trash, permanent delete, archive, spam & restore
    "trash_email": _mover("trash", "Moved to trash"),
    "delete_email": _mover("trash", "Moved to trash"),
    "move_to_trash": _mover("trash", "Moved to trash"),
    "permanent_delete_email": _permanent_delete,
    "archive_email": _mover("archive", "Archived"),
    "move_to_spam": _mover("spam", "Moved to spam"),
    "restore_to_inbox": _mover(
        "inbox",
        "Restored to inbox",
        fallback_folders=("trash", "archive", "spam"),
    ),

    # Read, star, priority & labels
    "mark_read": _flagger("read", True, "Marked as read"),
    "mark_unread": _flagger("read", False, "Marked as unread"),
    "star_email": _flagger("starred", True, "Starred"),
    "unstar_email": _flagger("starred", False, "Unstarred"),
    "set_priority": _set_priority,
    "add_label": _add_label,
    "remove_label": _remove_label,

    # Whole inbox & bulk folder operations
    "mark_all_read": _whole_inbox(
        "read", True, {"read": False},
        "Marked as read", "all_unread_inbox",
    ),
    "mark_all_unread": _whole_inbox(
        "read", False, {"read": True},
        "Marked as unread", "all_read_inbox",
    ),
    "mark_all_starred": _whole_inbox(
        "starred", True, None,
        "Starred", "all_inbox",
    ),
    "mark_all_unstarred": _whole_inbox(
        "starred", False, {"starred": True},
        "Unstarred", "all_starred_inbox",
    ),
    "archive_all_read": _archive_all_read,
    "empty_trash": _empty_trash,

    # Snooze & unsnooze
    "snooze_email": _snooze,
    "unsnooze_email": _unsnooze,

    # Calendar & meetings
    "create_meeting": _create_meeting,
    "update_meeting": _update_meeting,
    "delete_meeting": _delete_meeting,
    "add_email_meeting_to_calendar": _add_email_meeting_to_calendar,
    "dismiss_meeting_suggestion": _dismiss_meeting_suggestion,

    # Mailbox sync & AI classification
    "sync_mailboxes": _sync_mailboxes,
    "relabel_inbox": _relabel_inbox,

    # App settings, label rules & feedback
    "update_settings": _update_settings,
    "create_label_rule": _create_label_rule,
    "delete_label_rule": _delete_label_rule,
    "submit_feedback": _submit_feedback,
}


ACTION_TYPES = tuple(_EXECUTORS)


# --------------------------------------------------
# Fields Requiring Safe Text Values
# --------------------------------------------------

_QUERY_FIELDS = (
    "mailbox_id",
    "folder",
    "label",
    "label_name",
    "from_email",
    "subject",
    "keywords",
    "query",
    "email_id",
    "meeting_id",
)


# ==================================================
# MAIN ACTION EXECUTION
# ==================================================

def execute_action(
    user_id: str,
    action: dict,
) -> dict:
    """Validate and execute the requested workspace action."""

    # Step 1: Copy action data
    action = dict(action)

    # Step 2: Sanitize fields used in database queries
    for field in _QUERY_FIELDS:

        if field in action:
            value = action[field]

            if isinstance(value, (str, int, float)):
                action[field] = str(value).strip()
            else:
                action[field] = ""

    # Step 3: Normalize mailbox filter
    mailbox_id = str(
        action.get("mailbox_id") or ""
    ).strip().lower()

    if mailbox_id in ("", "all", "*", "any"):
        action["mailbox_id"] = None

    action = enrich_action_for_execute(user_id, action)

    # Step 4: Find the action executor
    action_type = action.get("type", "")

    executor = _EXECUTORS.get(action_type)

    # Step 5: Execute the action
    try:
        if not executor:
            raise ActionError(
                f"Unknown action type: {action.get('type')}"
            )

        result = executor(
            user_id,
            action,
        )

        status = "completed"

    # Step 6: Handle expected errors
    except ActionError as exc:
        result = {
            "details": str(exc)
        }

        status = "failed"

    # Step 7: Handle unexpected errors
    except Exception as exc:
        logger.exception(
            "Action %s failed",
            action.get("type"),
        )

        result = {
            "details": f"Action failed: {exc}"
        }

        status = "failed"

    # Step 8: Prepare target information
    target = action.get("to", "")

    if isinstance(target, list):
        target = ", ".join(target)

    # Step 9: Prepare final response
    response = {
        **{
            key: value
            for key, value in result.items()
            if key != "details"
        },
        "id": action.get("id"),
        "type": action.get("type", "unknown"),
        "label": action.get("label", ""),
        "description": action.get(
            "description",
            result.get("details", ""),
        ),
        "status": status,
        "target": target,
        "execution_details": result.get("details", ""),
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }

    return response
