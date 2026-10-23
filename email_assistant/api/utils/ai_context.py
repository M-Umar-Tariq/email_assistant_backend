"""Formatting stored email as context for a language model.

Used by the assistant (many emails at once) and by the per-email AI features.
"""

from datetime import datetime, timezone
from zoneinfo import ZoneInfo

# How many emails get their full body; the rest are listed as short previews.
FULL_CONTEXT_EMAILS = 12


def parse_timezone(name: str | None) -> ZoneInfo | None:
    try:
        return ZoneInfo(name) if name else None
    except Exception:
        return None


def format_now(tz: ZoneInfo | None) -> str:
    now = datetime.now(timezone.utc)
    return now.astimezone(tz).strftime("%A, %B %d, %Y %H:%M %Z") if tz else now.strftime("%A, %B %d, %Y %H:%M UTC")


def format_date(value, tz: ZoneInfo | None) -> str:
    if not isinstance(value, datetime):
        return str(value or "unknown")
    value = value if value.tzinfo else value.replace(tzinfo=timezone.utc)
    return (value.astimezone(tz) if tz else value).strftime("%B %d, %Y %I:%M %p")


def thread_context(doc: dict, max_chars: int = 1500) -> str:
    """The conversation's replies, oldest first, labelled by who sent them."""
    messages = [
        (reply.get("date", ""),
         f"[Reply from {reply.get('from_name', '')} <{reply.get('from_email', '')}> on {reply.get('date', '')}]",
         reply.get("body", ""))
        for reply in doc.get("thread_replies") or []
    ] + [
        (reply.get("date", ""),
         f"[Sent by you to {', '.join(map(str, reply.get('to') or []))} on {reply.get('date', '')}]",
         reply.get("body", ""))
        for reply in doc.get("sent_replies") or []
    ]
    if not messages:
        return ""
    messages.sort(key=lambda item: str(item[0]))
    return "\n--- CONVERSATION THREAD ---\n" + "\n".join(
        f"\n{header}\n{body[:max_chars]}" for _date, header, body in messages
    )


def _tags(doc: dict) -> str:
    tags = []
    if doc.get("priority") == "high":
        tags.append("HIGH PRIORITY")
    if doc.get("has_attachment"):
        names = ", ".join(a.get("filename", "") for a in doc.get("attachments") or [] if isinstance(a, dict))
        tags.append(f"ATTACHMENTS: {names}" if names else "HAS ATTACHMENTS")
    if doc.get("starred"):
        tags.append("STARRED")
    if not doc.get("read"):
        tags.append("UNREAD")
    if doc.get("labels"):
        tags.append(f"Labels: {', '.join(doc['labels'])}")
    return f"[{' | '.join(tags)}]" if tags else ""


def email_block(doc: dict, tz: ZoneInfo | None, full: bool) -> str:
    header = (
        f"**Email: {doc.get('subject') or '(no subject)'}** (ID: {doc['_id']})\n"
        f"From: {doc.get('from_name', '')} <{doc.get('from_email', '')}>\n"
        f"Date: {format_date(doc.get('original_date') or doc.get('date'), tz)} {_tags(doc)}"
    )
    if not full:
        return f"{header}\n{(doc.get('preview') or '')[:300]}"
    recipients = ", ".join(person.get("email", "") for person in doc.get("to") or [] if isinstance(person, dict))
    parts = [header, f"To: {recipients}" if recipients else "", "",
             (doc.get("body_text") or doc.get("preview") or "")[:2000]]
    if doc.get("attachment_text"):
        parts.append(f"\n[Attachment content]\n{doc['attachment_text'][:2000]}")
    parts.append(thread_context(doc))
    return "\n".join(part for part in parts if part)


def build_context(docs: list[dict], tz: ZoneInfo | None) -> str:
    return "\n\n━━━━━━━━━━\n\n".join(
        email_block(doc, tz, full=index < FULL_CONTEXT_EMAILS) for index, doc in enumerate(docs)
    )


def email_as_text(doc: dict, body_chars: int = 4000) -> str:
    """A single email rendered for a prompt, including attachment text and replies."""
    recipients = ", ".join(person.get("email", "") for person in doc.get("to") or [] if isinstance(person, dict))
    text = (
        f"From: {doc.get('from_name', '')} <{doc.get('from_email', '')}>\n"
        f"To: {recipients}\n"
        f"Subject: {doc.get('subject', '')}\n"
        f"Date: {doc.get('original_date') or doc.get('date')}\n\n"
        f"{(doc.get('body_text') or doc.get('preview') or '')[:body_chars]}"
    )
    if doc.get("attachment_text"):
        text += f"\n\n--- ATTACHMENT CONTENT ---\n{doc['attachment_text'][:8000]}"
    return text + thread_context(doc)
