
"""Parse raw RFC 822 emails into structured dictionaries."""

import base64
import email
import re

from datetime import datetime, timezone
from email.header import decode_header, make_header
from email.utils import getaddresses, parsedate_to_datetime

from api.controllers.mail.attachment_text import extract_attachments_from_message
from api.controllers.mail.bodies import clean_email_body


# --------------------------------------------------
# Constants
# --------------------------------------------------

MAX_HTML_BYTES = 512 * 1024
PREVIEW_LENGTH = 300


# --------------------------------------------------
# Decode Email Header
# --------------------------------------------------

def decode_header_value(raw) -> str:
    """Decode an email header into readable text."""

    if not raw:
        return ""

    try:
        decoded = make_header(
            decode_header(str(raw))
        )

        return str(decoded).strip()

    except Exception:
        return str(raw).strip()


# --------------------------------------------------
# Parse Email Addresses
# --------------------------------------------------

def parse_addresses(raw) -> list[dict]:
    """Extract names and email addresses from a header."""

    decoded = decode_header_value(raw)

    addresses = []

    for name, address in getaddresses([decoded]):

        # Skip invalid or empty email addresses
        if not address or "@" not in address:
            continue

        addresses.append({
            "name": name.strip().strip('"'),
            "email": address.strip().lower(),
        })

    return addresses


# --------------------------------------------------
# Decode MIME Part
# --------------------------------------------------

def _decode_part(part) -> str:
    """Decode the text content of an email MIME part."""

    payload = part.get_payload(decode=True)

    if not payload:
        return ""

    charset = part.get_content_charset() or "utf-8"

    try:
        return payload.decode(
            charset,
            errors="replace",
        )

    except LookupError:
        return payload.decode(
            "utf-8",
            errors="replace",
        )


# --------------------------------------------------
# Get First Matching MIME Part
# --------------------------------------------------

def _first_part(msg, content_type: str) -> str:
    """Find the first non-attachment MIME part with text."""

    for part in msg.walk():

        # Check content type and disposition
        if (
            part.get_content_type() == content_type
            and part.get_content_disposition() != "attachment"
        ):

            text = _decode_part(part)

            if text.strip():
                return text

    return ""


# --------------------------------------------------
# Extract Inline Images
# --------------------------------------------------

def _inline_images(msg) -> dict[str, str]:
    """Map image Content-IDs to Base64 data URLs."""

    images: dict[str, str] = {}

    for part in msg.walk():

        content_type = (
            part.get_content_type() or ""
        ).lower()

        content_id = (
            (part.get("Content-ID") or "")
            .strip()
            .strip("<>")
            .strip()
        )

        # Only process images with Content-IDs
        if not content_type.startswith("image/") or not content_id:
            continue

        payload = part.get_payload(decode=True)

        if payload:

            # Convert image to Base64
            encoded = base64.b64encode(
                payload
            ).decode("ascii")

            # Create image data URL
            images[content_id] = (
                f"data:{content_type};base64,{encoded}"
            )

    return images


# --------------------------------------------------
# Embed Inline Images into HTML
# --------------------------------------------------

def _embed_inline_images(
    html: str,
    images: dict[str, str],
) -> tuple[str, set[str]]:
    """Replace cid: image references with Base64 data URLs."""

    if not images:
        return html, set()

    used: set[str] = set()

    # Replace each matching image source
    def replace(match: re.Match) -> str:

        cid = (
            match.group(1)
            .strip()
            .strip("<>")
        )

        data_url = images.get(cid)

        # Keep original HTML if image is missing
        if not data_url:
            return match.group(0)

        used.add(cid)

        return f'src="{data_url}"'

    # Match HTML image sources using cid:
    pattern = r"""src\s*=\s*["']cid:([^"']+)["']"""

    embedded = re.sub(
        pattern,
        replace,
        html,
        flags=re.IGNORECASE,
    )

    # Keep original HTML if embedded content is too large
    if len(embedded) > MAX_HTML_BYTES:
        return html, set()

    return embedded, used


# --------------------------------------------------
# Parse Email Date
# --------------------------------------------------

def _parse_date(raw) -> datetime | None:
    """Convert an email Date header into a datetime."""

    if not raw:
        return None

    try:
        parsed = parsedate_to_datetime(
            str(raw)
        )

    except (TypeError, ValueError):
        return None

    if parsed is None:
        return None

    # Assume UTC for dates without timezone information
    if not parsed.tzinfo:
        return parsed.replace(
            tzinfo=timezone.utc
        )

    return parsed


# --------------------------------------------------
# Normalize Message-ID
# --------------------------------------------------

def normalize_message_id(raw: str) -> str:
    """Ensure a Message-ID is enclosed in angle brackets."""

    value = (raw or "").strip()

    if not value:
        return ""

    # Keep IDs already starting with <
    if value.startswith("<"):
        return value

    # Add angle brackets
    return f"<{value.strip('<>')}>"


# --------------------------------------------------
# Parse Sender Information
# --------------------------------------------------

def _sender(msg) -> dict:
    """Extract the sender name and email address."""

    senders = parse_addresses(
        msg.get("From")
    )

    # Fallback when no valid sender address exists
    if not senders:
        return {
            "from_name": decode_header_value(
                msg.get("From")
            ),
            "from_email": "",
        }

    # Use the first sender
    return {
        "from_name": senders[0]["name"],
        "from_email": senders[0]["email"],
    }


# ==================================================
# PARSE COMPLETE EMAIL MESSAGE
# ==================================================

def parse_message(
    raw: bytes,
    fallback_id: str,
) -> dict:
    """Parse raw email bytes into a structured dictionary."""

    # Step 1: Parse raw RFC 822 email
    msg = email.message_from_bytes(raw)

    # Step 2: Extract HTML body
    html = _first_part(
        msg,
        "text/html",
    )

    # Discard oversized HTML
    if len(html) > MAX_HTML_BYTES:
        html = ""

    # Step 3: Embed inline images
    inlined_cids: set[str] = set()

    if html:
        images = _inline_images(msg)

        html, inlined_cids = _embed_inline_images(
            html,
            images,
        )

    # Step 4: Extract and clean plain text
    plain_text = _first_part(
        msg,
        "text/plain",
    )

    text = clean_email_body(
        plain_text or html
    )

    # Step 5: Extract attachments
    all_attachments = extract_attachments_from_message(
        msg
    )

    attachments = []

    for attachment in all_attachments:

        content_id = attachment["content_id"]

        # Exclude images embedded in the HTML body
        if content_id and content_id in inlined_cids:
            continue

        attachments.append(attachment)

    # Step 6: Extract calendar invitation content
    calendar_parts = []

    for part in msg.walk():

        content_type = part.get_content_type()

        filename = (
            part.get_filename() or ""
        ).lower()

        is_calendar = (
            content_type in ("text/calendar", "application/ics")
            or filename.endswith(".ics")
        )

        if is_calendar:
            calendar_parts.append(
                _decode_part(part)
            )

    calendar_text = "\n".join(calendar_parts)

    # Step 7: Extract referenced Message-IDs
    references = []

    reference_header = str(
        msg.get("References") or ""
    )

    for ref in reference_header.split():

        if ref.strip():
            references.append(
                normalize_message_id(ref)
            )

    # Step 8: Prepare message information
    message_id = (
        normalize_message_id(
            msg.get("Message-ID", "")
        )
        or fallback_id
    )

    in_reply_to = normalize_message_id(
        str(msg.get("In-Reply-To") or "").split(" ")[0]
    )

    # Step 9: Return structured email data
    return {
        "message_id": message_id,
        "in_reply_to": in_reply_to,
        "references": references,

        "subject": decode_header_value(
            msg.get("Subject")
        ),

        **_sender(msg),

        "to": parse_addresses(
            msg.get("To")
        ),

        "cc": parse_addresses(
            msg.get("Cc")
        ),

        "date": _parse_date(
            msg.get("Date")
        ),

        "body_text": text,
        "body_html": html,
        "preview": text[:PREVIEW_LENGTH] or "(no preview)",

        "attachments": attachments,
        "calendar_text": calendar_text,
    }
