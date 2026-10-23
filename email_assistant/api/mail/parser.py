"""Parse raw RFC 822 messages into plain dicts used by sync and storage."""

import base64
import email
import re
from datetime import datetime, timezone
from email.header import decode_header, make_header
from email.utils import getaddresses, parsedate_to_datetime

from api.utils.attachment_text import extract_attachments_from_message
from api.utils.email_body import clean_email_body

MAX_HTML_BYTES = 512 * 1024
PREVIEW_LENGTH = 300


def decode_header_value(raw) -> str:
    if not raw:
        return ""
    try:
        return str(make_header(decode_header(str(raw)))).strip()
    except Exception:
        return str(raw).strip()


def parse_addresses(raw) -> list[dict]:
    decoded = decode_header_value(raw)
    return [
        {"name": name.strip().strip('"'), "email": address.strip().lower()}
        for name, address in getaddresses([decoded])
        if address and "@" in address
    ]


def _decode_part(part) -> str:
    payload = part.get_payload(decode=True)
    if not payload:
        return ""
    charset = part.get_content_charset() or "utf-8"
    try:
        return payload.decode(charset, errors="replace")
    except LookupError:
        return payload.decode("utf-8", errors="replace")


def _first_part(msg, content_type: str) -> str:
    for part in msg.walk():
        if part.get_content_type() == content_type and part.get_content_disposition() != "attachment":
            text = _decode_part(part)
            if text.strip():
                return text
    return ""


def _inline_images(msg) -> dict[str, str]:
    """Map Content-ID -> data URL for inline images, so HTML bodies render offline."""
    images: dict[str, str] = {}
    for part in msg.walk():
        content_type = (part.get_content_type() or "").lower()
        content_id = (part.get("Content-ID") or "").strip().strip("<>").strip()
        if not content_type.startswith("image/") or not content_id:
            continue
        payload = part.get_payload(decode=True)
        if payload:
            images[content_id] = f"data:{content_type};base64,{base64.b64encode(payload).decode('ascii')}"
    return images


def _embed_inline_images(html: str, images: dict[str, str]) -> tuple[str, set[str]]:
    """Inline `cid:` images as data URLs. Returns the HTML and the Content-IDs it used."""
    if not images:
        return html, set()
    used: set[str] = set()

    def replace(match: re.Match) -> str:
        cid = match.group(1).strip().strip("<>")
        data_url = images.get(cid)
        if not data_url:
            return match.group(0)
        used.add(cid)
        return f'src="{data_url}"'

    embedded = re.sub(r'src\s*=\s*["\']cid:([^"\']+)["\']', replace, html, flags=re.IGNORECASE)
    if len(embedded) > MAX_HTML_BYTES:
        return html, set()
    return embedded, used


def _parse_date(raw) -> datetime | None:
    if not raw:
        return None
    try:
        parsed = parsedate_to_datetime(str(raw))
    except (TypeError, ValueError):
        return None
    if parsed is None:
        return None
    return parsed if parsed.tzinfo else parsed.replace(tzinfo=timezone.utc)


def normalize_message_id(raw: str) -> str:
    value = (raw or "").strip()
    if not value:
        return ""
    return value if value.startswith("<") else f"<{value.strip('<>')}>"


def parse_message(raw: bytes, fallback_id: str) -> dict:
    """Parse raw message bytes. `fallback_id` is used when the message has no Message-ID."""
    msg = email.message_from_bytes(raw)

    html = _first_part(msg, "text/html")
    if len(html) > MAX_HTML_BYTES:
        html = ""
    inlined_cids: set[str] = set()
    if html:
        html, inlined_cids = _embed_inline_images(html, _inline_images(msg))
    text = clean_email_body(_first_part(msg, "text/plain") or html)

    # Images the HTML references by Content-ID are part of the body, not attachments the
    # user should see — some senders mark decorative icons as "attachment" regardless.
    attachments = [
        a for a in extract_attachments_from_message(msg)
        if not (a["content_id"] and a["content_id"] in inlined_cids)
    ]
    calendar_text = "\n".join(
        _decode_part(part) for part in msg.walk()
        if part.get_content_type() in ("text/calendar", "application/ics")
        or (part.get_filename() or "").lower().endswith(".ics")
    )
    references = [normalize_message_id(ref) for ref in str(msg.get("References") or "").split() if ref.strip()]

    return {
        "message_id": normalize_message_id(msg.get("Message-ID", "")) or fallback_id,
        "in_reply_to": normalize_message_id(str(msg.get("In-Reply-To") or "").split(" ")[0]),
        "references": references,
        "subject": decode_header_value(msg.get("Subject")),
        **_sender(msg),
        "to": parse_addresses(msg.get("To")),
        "cc": parse_addresses(msg.get("Cc")),
        "date": _parse_date(msg.get("Date")),
        "body_text": text,
        "body_html": html,
        "preview": text[:PREVIEW_LENGTH] or "(no preview)",
        "attachments": attachments,
        "calendar_text": calendar_text,
    }


def _sender(msg) -> dict:
    senders = parse_addresses(msg.get("From"))
    if not senders:
        return {"from_name": decode_header_value(msg.get("From")), "from_email": ""}
    return {"from_name": senders[0]["name"], "from_email": senders[0]["email"]}
