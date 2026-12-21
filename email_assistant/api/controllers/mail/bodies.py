
"""Database operations for storing and retrieving email HTML bodies."""

from pymongo import UpdateOne

from database.db import email_bodies_col


# --------------------------------------------------
# Save a Single Email HTML Body
# --------------------------------------------------

def save(
    email_id: str,
    user_id: str,
    mailbox_id: str,
    message_id: str,
    html: str,
) -> None:

    # Skip empty HTML content
    if not html:
        return

    # Find email body by email ID and message ID
    query = {
        "email_id": email_id,
        "message_id": message_id,
    }

    # Prepare fields to save
    updates = {
        "$set": {
            "user_id": user_id,
            "mailbox_id": mailbox_id,
            "html": html,
        }
    }

    # Insert a new document or update an existing one
    email_bodies_col().update_one(
        query,
        updates,
        upsert=True,
    )


# --------------------------------------------------
# Save Multiple Email HTML Bodies
# --------------------------------------------------

def save_many(rows: list[dict]) -> None:
    """Save multiple email HTML bodies, skipping empty HTML."""

    # Prepare MongoDB bulk operations
    operations = []

    for row in rows:

        # Skip rows without HTML content
        if not row.get("html"):
            continue

        # Find email body
        query = {
            "email_id": row["email_id"],
            "message_id": row["message_id"],
        }

        # Prepare fields to save
        updates = {
            "$set": {
                "user_id": row["user_id"],
                "mailbox_id": row["mailbox_id"],
                "html": row["html"],
            }
        }

        # Add update operation
        operation = UpdateOne(
            query,
            updates,
            upsert=True,
        )

        operations.append(operation)

    # Execute bulk write only when operations exist
    if operations:
        email_bodies_col().bulk_write(
            operations,
            ordered=False,
        )


# --------------------------------------------------
# Get HTML Bodies by Message ID
# --------------------------------------------------

def html_by_message(email_id: str) -> dict[str, str]:
    """Return stored HTML bodies, keyed by Message-ID."""

    # Find all HTML bodies belonging to the email
    query = {
        "email_id": email_id
    }

    # Retrieve only required fields
    projection = {
        "message_id": 1,
        "html": 1,
    }

    # Fetch stored HTML bodies
    docs = email_bodies_col().find(
        query,
        projection,
    )

    # Build a mapping of Message-ID to HTML
    html_map = {}

    for doc in docs:

        message_id = doc["message_id"]
        html = doc.get("html") or ""

        html_map[message_id] = html

    return html_map


# --------------------------------------------------
# Delete HTML Bodies for Multiple Emails
# --------------------------------------------------

def delete_for_emails(email_ids: list[str]) -> None:

    # Delete only when email IDs are provided
    if email_ids:

        query = {
            "email_id": {
                "$in": email_ids
            }
        }

        email_bodies_col().delete_many(query)


# --------------------------------------------------
# Delete HTML Bodies for User or Mailbox
# --------------------------------------------------

def delete_for_scope(
    user_id: str,
    mailbox_id: str | None = None,
) -> None:

    # Filter by user
    query = {
        "user_id": user_id
    }

    # Optionally filter by mailbox
    if mailbox_id:
        query["mailbox_id"] = mailbox_id

    # Delete matching HTML bodies
    email_bodies_col().delete_many(query)


"""Turn raw email bodies (plain text or HTML) into readable plain text."""

import re
from html import unescape

# A URL longer than this is a tracking or redirect link, not something worth reading.
LONG_URL_LENGTH = 50
# Collapse runs of more than two blank lines.
MAX_CONSECUTIVE_NEWLINES = 3

_INVISIBLE_BLOCKS = re.compile(r"<(style|script|head)[^>]*>.*?</\1>", re.IGNORECASE | re.DOTALL)
_LINE_BREAK_TAGS = re.compile(r"<\s*(br|/p|/div|/tr|/li|/h[1-6])[^>]*>", re.IGNORECASE)


def clean_email_body(raw: str) -> str:
    """Strip HTML, shorten long tracking URLs and normalise whitespace."""
    if not raw or not raw.strip():
        return ""
    text = _INVISIBLE_BLOCKS.sub(" ", raw)
    text = _LINE_BREAK_TAGS.sub("\n", text)
    text = re.sub(r"<[^>]+>", " ", text)
    text = unescape(text)
    text = re.sub(rf"https?://[^\s\])\"]{{{LONG_URL_LENGTH},}}", "[link]", text)
    text = re.sub(r"[ \t ]+", " ", text)
    text = re.sub(r" *\n *", "\n", text)
    text = re.sub(rf"\n{{{MAX_CONSECUTIVE_NEWLINES},}}", "\n\n", text)
    return text.strip()
