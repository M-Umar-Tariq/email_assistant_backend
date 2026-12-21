
"""Format stored emails as context for language models."""

from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo


# --------------------------------------------------
# Constants
# --------------------------------------------------

FULL_CONTEXT_EMAILS = 12


# --------------------------------------------------
# Timezone Helpers
# --------------------------------------------------

def parse_timezone(name: str | None) -> ZoneInfo | timezone | None:
    """Convert an IANA timezone name, or a UTC offset in minutes, into a tzinfo.

    Clients that cannot resolve an IANA name (e.g. Dart's `DateTime.timeZoneName`,
    which returns an abbreviation like "PKT" rather than "Asia/Karachi") send the
    numeric UTC offset in minutes instead. Accept both so "today" boundaries are
    still computed in the user's actual local day rather than silently falling
    back to UTC.
    """

    if not name:
        return None

    try:
        return ZoneInfo(name)
    except Exception:
        pass

    try:
        return timezone(timedelta(minutes=int(name)))
    except Exception:
        return None


def format_now(tz: ZoneInfo | None) -> str:
    """Format the current date and time."""

    now = datetime.now(timezone.utc)

    if tz:
        return now.astimezone(tz).strftime(
            "%A, %B %d, %Y %H:%M %Z"
        )

    return now.strftime(
        "%A, %B %d, %Y %H:%M UTC"
    )


def format_date(value, tz: ZoneInfo | None) -> str:
    """Format an email date using the selected timezone."""

    if not isinstance(value, datetime):
        return str(value or "unknown")

    # Treat naive datetimes as UTC
    if not value.tzinfo:
        value = value.replace(tzinfo=timezone.utc)

    # Convert to the requested timezone
    if tz:
        value = value.astimezone(tz)

    return value.strftime("%B %d, %Y %I:%M %p")


# --------------------------------------------------
# Format Conversation Thread
# --------------------------------------------------

def thread_context(doc: dict, max_chars: int = 1500) -> str:
    """Format received and sent replies, ordered by date."""

    messages = []

    # Add received replies
    for reply in doc.get("thread_replies") or []:

        date = reply.get("date", "")

        header = (
            f"[Reply from {reply.get('from_name', '')} "
            f"<{reply.get('from_email', '')}> on {date}]"
        )

        body = reply.get("body", "")

        messages.append((date, header, body))

    # Add sent replies
    for reply in doc.get("sent_replies") or []:

        date = reply.get("date", "")

        recipients = ", ".join(
            map(str, reply.get("to") or [])
        )

        header = (
            f"[Sent by you to {recipients} on {date}]"
        )

        body = reply.get("body", "")

        messages.append((date, header, body))

    if not messages:
        return ""

    # Sort replies by their date values
    messages.sort(key=lambda item: str(item[0]))

    # Format conversation messages
    lines = []

    for _date, header, body in messages:
        lines.append(
            f"\n{header}\n{body[:max_chars]}"
        )

    return (
        "\n--- CONVERSATION THREAD ---\n"
        + "\n".join(lines)
    )


# --------------------------------------------------
# Format Email Tags
# --------------------------------------------------

def _tags(doc: dict) -> str:
    """Format email priority, attachments, and status labels."""

    tags = []

    # High priority
    if doc.get("priority") == "high":
        tags.append("HIGH PRIORITY")

    # Attachments
    if doc.get("has_attachment"):

        filenames = []

        for attachment in doc.get("attachments") or []:
            if isinstance(attachment, dict):
                filenames.append(
                    attachment.get("filename", "")
                )

        names = ", ".join(filenames)

        if names:
            tags.append(f"ATTACHMENTS: {names}")
        else:
            tags.append("HAS ATTACHMENTS")

    # Starred status
    if doc.get("starred"):
        tags.append("STARRED")

    # Unread status
    if not doc.get("read"):
        tags.append("UNREAD")

    # Custom labels
    if doc.get("labels"):
        tags.append(
            f"Labels: {', '.join(doc['labels'])}"
        )

    if not tags:
        return ""

    return f"[{' | '.join(tags)}]"


# --------------------------------------------------
# Format a Single Email Block
# --------------------------------------------------

def email_block(
    doc: dict,
    tz: ZoneInfo | None,
    full: bool,
) -> str:
    """Format an email using its full body or a short preview."""

    subject = doc.get("subject") or "(no subject)"

    date = format_date(
        doc.get("original_date") or doc.get("date"),
        tz,
    )

    # Build email header
    header = (
        f"**Email: {subject}** (ID: {doc['_id']})\n"
        f"From: {doc.get('from_name', '')} "
        f"<{doc.get('from_email', '')}>\n"
        f"Date: {date} {_tags(doc)}"
    )

    # Return short preview when full content is not needed
    if not full:
        preview = (
            doc.get("preview") or ""
        )[:300]

        return f"{header}\n{preview}"

    # Get recipient email addresses
    recipients = ", ".join(
        person.get("email", "")
        for person in doc.get("to") or []
        if isinstance(person, dict)
    )

    # Get email body
    body = (
        doc.get("body_text")
        or doc.get("preview")
        or ""
    )[:2000]

    # Prepare full email content
    parts = [
        header,
        f"To: {recipients}" if recipients else "",
        "",
        body,
    ]

    # Include attachment text
    if doc.get("attachment_text"):
        parts.append(
            f"\n[Attachment content]\n"
            f"{doc['attachment_text'][:2000]}"
        )

    # Include conversation replies
    parts.append(thread_context(doc))

    return "\n".join(
        part for part in parts if part
    )


# --------------------------------------------------
# Build Context from Multiple Emails
# --------------------------------------------------

def build_context(
    docs: list[dict],
    tz: ZoneInfo | None,
) -> str:
    """Combine emails into a single context for the language model."""

    blocks = []

    for index, doc in enumerate(docs):

        # Include the full body for the first 12 emails
        full = index < FULL_CONTEXT_EMAILS

        block = email_block(
            doc,
            tz,
            full=full,
        )

        blocks.append(block)

    # Separate emails with a visual divider
    return "\n\n━━━━━━━━━━\n\n".join(blocks)


# --------------------------------------------------
# Format One Email for AI
# --------------------------------------------------

def email_as_text(
    doc: dict,
    body_chars: int = 4000,
) -> str:
    """Format one email with attachments and conversation replies."""

    # Get recipient email addresses
    recipients = ", ".join(
        person.get("email", "")
        for person in doc.get("to") or []
        if isinstance(person, dict)
    )

    # Get email body
    body = (
        doc.get("body_text")
        or doc.get("preview")
        or ""
    )[:body_chars]

    # Build email text
    text = (
        f"From: {doc.get('from_name', '')} "
        f"<{doc.get('from_email', '')}>\n"
        f"To: {recipients}\n"
        f"Subject: {doc.get('subject', '')}\n"
        f"Date: {doc.get('original_date') or doc.get('date')}\n\n"
        f"{body}"
    )

    # Include attachment content
    if doc.get("attachment_text"):
        text += (
            f"\n\n--- ATTACHMENT CONTENT ---\n"
            f"{doc['attachment_text'][:8000]}"
        )

    # Include conversation thread
    return text + thread_context(doc)
