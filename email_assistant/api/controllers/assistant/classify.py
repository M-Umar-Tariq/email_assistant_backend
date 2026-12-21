
"""LLM-based email classification and meeting detection.

Features:
- Assign custom email labels
- Classify email priority
- Detect meetings from ICS calendar data
- Extract meetings using an LLM

Emails are processed in batches of 15.
LLM failures return default values.
"""

import logging
import re
from datetime import datetime, timezone

from api.controllers.assistant.llm import chat, parse_json_value
from api.prompts import (
    LABEL_BATCH_PROMPT,
    MEETING_EXTRACTION_PROMPT,
    PRIORITY_BATCH_PROMPT,
    PRIORITY_HINT,
)


# --------------------------------------------------
# Constants
# --------------------------------------------------

logger = logging.getLogger(__name__)

BATCH_SIZE = 15

PRIORITIES = (
    "high",
    "medium",
    "low",
)


# ==================================================
# SHARED LLM HELPERS
# ==================================================


def _email_line(index: int, email: dict) -> str:
    """Format one email for an LLM prompt."""

    return (
        f"[{index}] From: {email.get('from_name', '')} "
        f"<{email.get('from_email', '')}> | "
        f"Subject: {email.get('subject', '')} | "
        f"Preview: {(email.get('preview') or '')[:150]}"
    )


def _llm_list(
    system_prompt: str,
    user_message: str,
    expected_length: int,
) -> list | None:
    """Request a JSON list of the expected length."""

    try:
        # Call the language model with fast/cheaper tier
        response = chat(
            system_prompt,
            user_message,
            temperature=0.1,
            tier="fast",
        )

        # Parse JSON response
        parsed = parse_json_value(response)

    except Exception as exc:
        logger.warning(
            "LLM classification call failed: %s",
            exc,
        )
        return None

    # Validate response type and length
    if isinstance(parsed, list) and len(parsed) == expected_length:
        return parsed

    return None


def _in_batches(items: list, fn) -> list:
    """Process items in groups of 15."""

    results: list = []

    for start in range(0, len(items), BATCH_SIZE):

        # Select current batch
        batch = items[start:start + BATCH_SIZE]

        # Process batch and collect results
        batch_results = fn(batch)

        results.extend(batch_results)

    return results


# ==================================================
# EMAIL LABEL CLASSIFICATION
# ==================================================


def assign_labels_batch(
    emails: list[dict],
    label_rules: list[dict],
) -> list[list[str]]:
    """Assign matching user-defined labels to each email."""

    # Keep rules that have a name
    rules = [
        rule
        for rule in label_rules
        if rule.get("name")
    ]

    # Return empty labels when no emails or rules exist
    if not emails or not rules:
        return [[] for _ in emails]

    # Get valid label names
    valid_names = {
        rule["name"]
        for rule in rules
    }

    # Format label instructions
    rules_text = "\n".join(
        f'  - "{rule["name"]}": {rule.get("instruction", "")}'
        for rule in rules
    )

    # --------------------------------------------------
    # Process One Labeling Batch
    # --------------------------------------------------

    def label_batch(batch: list[dict]) -> list[list[str]]:

        system_prompt = LABEL_BATCH_PROMPT.format(rules_text=rules_text, count=len(batch))

        # Format emails for the LLM
        items = "\n".join(
            _email_line(index, email)
            for index, email in enumerate(batch)
        )

        user_message = (
            f"Label these {len(batch)} emails:\n\n{items}"
        )

        # Generate labels
        parsed = _llm_list(
            system_prompt,
            user_message,
            len(batch),
        )

        # Return empty labels if classification failed
        if parsed is None:
            return [[] for _ in batch]

        # Validate generated labels
        results = []

        for item in parsed:

            if not isinstance(item, list):
                results.append([])
                continue

            # Keep only valid label names
            labels = {
                name
                for name in item
                if name in valid_names
            }

            # Remove duplicates and sort labels
            results.append(sorted(labels))

        return results

    # Process all emails in batches
    return _in_batches(emails, label_batch)


# ==================================================
# EMAIL PRIORITY CLASSIFICATION
# ==================================================


def classify_emails_batch(
    emails: list[dict],
    user_id: str = "",
) -> list[str]:
    """Assign high, medium, or low priority to each email."""

    if not emails:
        return []

    preferences = ""

    if user_id:
        from api.controllers.settings.services import (
            get_user_preferences_prompt,
        )

        preferences = get_user_preferences_prompt(user_id)

    # --------------------------------------------------
    # Process One Priority Batch
    # --------------------------------------------------

    def classify_batch(batch: list[dict]) -> list[str]:

        hint = PRIORITY_HINT.format(preferences=preferences) if preferences else ""
        system_prompt = PRIORITY_BATCH_PROMPT.format(hint=hint, count=len(batch))

        # Format emails
        items = "\n".join(
            _email_line(index, email)
            for index, email in enumerate(batch)
        )

        user_message = (
            f"Classify these {len(batch)} emails:\n\n{items}"
        )

        # Ask the LLM for priorities
        parsed = _llm_list(
            system_prompt,
            user_message,
            len(batch),
        )

        # Use medium priority when classification fails
        if parsed is None:
            return ["medium"] * len(batch)

        # Validate individual priorities
        results = []

        for item in parsed:

            if (
                isinstance(item, dict)
                and item.get("priority") in PRIORITIES
            ):
                priority = item.get("priority")
            else:
                priority = "medium"

            results.append(priority)

        return results

    return _in_batches(emails, classify_batch)


# ==================================================
# ICS CALENDAR PARSING
# ==================================================


# Match VEVENT blocks in calendar text
_VEVENT = re.compile(
    r"BEGIN:VEVENT(.+?)END:VEVENT",
    re.IGNORECASE | re.DOTALL,
)


def _ics_field(
    block: str,
    name: str,
) -> str | None:
    """Extract a field from an ICS event."""

    pattern = rf"^{name}[^:\r\n]*:\s*([^\r\n]+)"

    match = re.search(
        pattern,
        block,
        re.IGNORECASE | re.MULTILINE,
    )

    if match:
        return match.group(1).strip()

    return None


def _parse_ics_datetime(
    raw: str | None,
) -> datetime | None:
    """Parse basic ICS date formats and interpret them as UTC."""

    if not raw:
        return None

    # Keep digits and remove T separator
    digits = re.sub(
        r"[^0-9T]",
        "",
        raw,
    ).replace("T", "")

    # Supported date formats
    formats = (
        ("%Y%m%d%H%M%S", 14),
        ("%Y%m%d", 8),
    )

    for fmt, length in formats:

        if len(digits) >= length:

            try:
                date = datetime.strptime(
                    digits[:length],
                    fmt,
                )

                return date.replace(
                    tzinfo=timezone.utc
                )

            except ValueError:
                return None

    return None


# --------------------------------------------------
# Extract Meetings from ICS
# --------------------------------------------------

def parse_ics_events(text: str) -> list[dict]:
    """Extract valid calendar events from iCalendar text."""

    # Check whether calendar events exist
    if not text or "BEGIN:VEVENT" not in text.upper():
        return []

    # Remove folded ICS line breaks
    unfolded = re.sub(
        r"\r?\n[ \t]",
        "",
        text,
    )

    events = []

    # Process each calendar event
    for match in _VEVENT.finditer(unfolded):

        block = match.group(1)

        # Extract start and end times
        start = _parse_ics_datetime(
            _ics_field(block, "DTSTART")
        )

        end = _parse_ics_datetime(
            _ics_field(block, "DTEND")
        )

        # Skip invalid meeting times
        if not start or not end or end <= start:
            continue

        # Extract attendee lines
        attendee_lines = re.findall(
            r"^ATTENDEE[^:\r\n]*:\s*([^\r\n]+)",
            block,
            re.IGNORECASE | re.MULTILINE,
        )

        attendees = []

        for line in attendee_lines:

            # Only include values containing @
            if "@" not in line:
                continue

            email = (
                line.lower()
                .split("mailto:", 1)[-1]
                .strip()
            )

            attendees.append(email)

        # Extract meeting title
        title = (
            _ics_field(block, "SUMMARY") or "Meeting"
        ).replace("\\,", ",")[:500]

        # Extract meeting location
        location = (
            _ics_field(block, "LOCATION") or ""
        ).replace("\\,", ",") or None

        # Save extracted event
        events.append({
            "title": title,
            "start": start,
            "end": end,
            "location": location,
            "attendees": attendees,
        })

    return events


# ==================================================
# NORMALIZE LLM MEETING OUTPUT
# ==================================================


def _normalize_meeting(raw) -> dict | None:
    """Validate and normalize a meeting generated by the LLM."""

    # Require a dictionary
    if not isinstance(raw, dict):
        return None

    # Parse meeting start and end
    try:
        start = datetime.fromisoformat(
            str(raw.get("start")).replace("Z", "+00:00")
        )

        end = datetime.fromisoformat(
            str(raw.get("end")).replace("Z", "+00:00")
        )

    except (TypeError, ValueError):
        return None

    # Assume UTC for dates without timezone information
    if not start.tzinfo:
        start = start.replace(tzinfo=timezone.utc)

    if not end.tzinfo:
        end = end.replace(tzinfo=timezone.utc)

    # End time must be after start time
    if end <= start:
        return None

    # Normalize attendees
    attendees = raw.get("attendees") or []

    if isinstance(attendees, str):
        attendees = [attendees]

    if isinstance(attendees, list):
        attendees = [
            str(attendee).strip()
            for attendee in attendees
            if attendee
        ][:50]
    else:
        attendees = []

    # Return normalized meeting
    return {
        "title": str(
            raw.get("title") or "Meeting"
        ).strip()[:500],

        "start": start,
        "end": end,
        "location": raw.get("location") or None,
        "attendees": attendees,
    }


# ==================================================
# EXTRACT MEETINGS FROM EMAILS
# ==================================================


def extract_meetings_batch(
    emails: list[dict],
) -> list[dict | None]:
    """Detect at most one meeting per email.

    ICS calendar data takes priority over LLM detection.
    """

    if not emails:
        return []

    # --------------------------------------------------
    # Process One Meeting Extraction Batch
    # --------------------------------------------------

    def extract_batch(
        batch: list[dict],
    ) -> list[dict | None]:

        results: list[dict | None] = []
        needs_llm: list[int] = []

        # Step 1: Check each email for ICS calendar events
        for index, email in enumerate(batch):

            calendar_text = (
                (email.get("calendar_text") or "")
                + "\n"
                + (email.get("body") or "")
            )

            events = parse_ics_events(calendar_text)

            # Use the first ICS event when available
            results.append(
                events[0] if events else None
            )

            # Track emails requiring LLM analysis
            if not events:
                needs_llm.append(index)

        # Stop if every email already has an ICS meeting
        if not needs_llm:
            return results

        # Step 2: Format only emails without ICS events
        items = []

        for position, index in enumerate(needs_llm):

            email = batch[index]

            body = (
                email.get("body")
                or email.get("preview")
                or ""
            )[:1200]

            item = (
                f"[{position}] Email date: {email.get('email_date', '')}\n"
                f"    From: {email.get('from_name', '')} <{email.get('from_email', '')}>\n"
                f"    Subject: {email.get('subject', '')}\n"
                f"    Body excerpt: {body}"
            )

            items.append(item)

        email_text = "\n".join(items)

        system_prompt = MEETING_EXTRACTION_PROMPT.format(count=len(needs_llm))

        user_message = (
            f"Extract meetings from these emails:\n\n{email_text}"
        )

        # Step 4: Extract meetings with the LLM
        parsed = _llm_list(
            system_prompt,
            user_message,
            len(needs_llm),
        )

        # Step 5: Normalize successful LLM results
        if parsed is not None:

            for position, index in enumerate(needs_llm):

                results[index] = _normalize_meeting(
                    parsed[position]
                )

        # Return results in the original email order
        return results

    return _in_batches(emails, extract_batch)
