"""LLM-based email enrichment: priority, user-defined labels and meeting detection.

Every function takes a list of email dicts (subject, from_name, from_email, preview, ...)
and returns a list of the same length. LLM failures degrade to neutral defaults.
"""

import logging
import re
from datetime import datetime, timezone

from api.utils.llm import chat, parse_json_value

logger = logging.getLogger(__name__)

BATCH_SIZE = 15
PRIORITIES = ("high", "medium", "low")


def _email_line(index: int, email: dict) -> str:
    return (
        f"[{index}] From: {email.get('from_name', '')} <{email.get('from_email', '')}> | "
        f"Subject: {email.get('subject', '')} | Preview: {(email.get('preview') or '')[:150]}"
    )


def _llm_list(system_prompt: str, user_message: str, expected_length: int) -> list | None:
    """Ask the LLM for a JSON array of `expected_length` items; None on any failure."""
    try:
        parsed = parse_json_value(chat(system_prompt, user_message, temperature=0.1))
    except Exception as exc:
        logger.warning("LLM classification call failed: %s", exc)
        return None
    if isinstance(parsed, list) and len(parsed) == expected_length:
        return parsed
    return None


def _in_batches(items: list, fn) -> list:
    results: list = []
    for start in range(0, len(items), BATCH_SIZE):
        results.extend(fn(items[start:start + BATCH_SIZE]))
    return results


# ── Labels ───────────────────────────────────────────────────────────────────

def assign_labels_batch(emails: list[dict], label_rules: list[dict]) -> list[list[str]]:
    """Return, per email, the user-defined label names that clearly apply."""
    rules = [r for r in label_rules if r.get("name")]
    if not emails or not rules:
        return [[] for _ in emails]
    valid_names = {r["name"] for r in rules}
    rules_text = "\n".join(f'  - "{r["name"]}": {r.get("instruction", "")}' for r in rules)

    def label_batch(batch: list[dict]) -> list[list[str]]:
        system_prompt = (
            "You are an email labeling assistant. Apply ONLY these user-defined labels:\n"
            f"{rules_text}\n\n"
            "Apply a label only when the email clearly matches its instruction. "
            "Multiple labels are allowed; no label is fine. Use label names exactly as given.\n"
            f"Return ONLY a JSON array with exactly {len(batch)} elements (same order as input); "
            "each element is an array of label names."
        )
        items = "\n".join(_email_line(i, e) for i, e in enumerate(batch))
        parsed = _llm_list(system_prompt, f"Label these {len(batch)} emails:\n\n{items}", len(batch))
        if parsed is None:
            return [[] for _ in batch]
        return [
            sorted({name for name in item if name in valid_names}) if isinstance(item, list) else []
            for item in parsed
        ]

    return _in_batches(emails, label_batch)


# ── Priority ─────────────────────────────────────────────────────────────────

def classify_emails_batch(emails: list[dict], user_id: str = "") -> list[str]:
    """Return one of high / medium / low for each email."""
    if not emails:
        return []
    prefs_hint = ""
    if user_id:
        from api.controllers.settings.services import get_user_preferences_prompt
        prefs = get_user_preferences_prompt(user_id)
        if prefs:
            prefs_hint = f"{prefs}\nUse these preferences to improve prioritisation.\n\n"

    def classify_batch(batch: list[dict]) -> list[str]:
        system_prompt = (
            "You are an email priority classifier. Assign exactly one priority per email:\n"
            "- high: urgent actions, hard deadlines, security/legal/financial risk, client-critical items.\n"
            "- medium: standard work communication, project updates, routine requests.\n"
            "- low: newsletters, promotions, social notifications, bulk messages.\n\n"
            f"{prefs_hint}"
            f"Return ONLY a JSON array with exactly {len(batch)} elements, in order, "
            'each an object {"priority": "high|medium|low"}.'
        )
        items = "\n".join(_email_line(i, e) for i, e in enumerate(batch))
        parsed = _llm_list(system_prompt, f"Classify these {len(batch)} emails:\n\n{items}", len(batch))
        if parsed is None:
            return ["medium"] * len(batch)
        return [
            item.get("priority") if isinstance(item, dict) and item.get("priority") in PRIORITIES else "medium"
            for item in parsed
        ]

    return _in_batches(emails, classify_batch)


# ── Meetings ─────────────────────────────────────────────────────────────────

_VEVENT = re.compile(r"BEGIN:VEVENT(.+?)END:VEVENT", re.IGNORECASE | re.DOTALL)


def _ics_field(block: str, name: str) -> str | None:
    match = re.search(rf"^{name}[^:\r\n]*:\s*([^\r\n]+)", block, re.IGNORECASE | re.MULTILINE)
    return match.group(1).strip() if match else None


def _parse_ics_datetime(raw: str | None) -> datetime | None:
    """Parse the basic ICS forms (20260407T130000Z, 20260407T130000, 20260407) as UTC."""
    if not raw:
        return None
    digits = re.sub(r"[^0-9T]", "", raw).replace("T", "")
    for fmt, length in (("%Y%m%d%H%M%S", 14), ("%Y%m%d", 8)):
        if len(digits) >= length:
            try:
                return datetime.strptime(digits[:length], fmt).replace(tzinfo=timezone.utc)
            except ValueError:
                return None
    return None


def parse_ics_events(text: str) -> list[dict]:
    """Extract VEVENTs from raw iCalendar text."""
    if not text or "BEGIN:VEVENT" not in text.upper():
        return []
    unfolded = re.sub(r"\r?\n[ \t]", "", text)
    events = []
    for match in _VEVENT.finditer(unfolded):
        block = match.group(1)
        start = _parse_ics_datetime(_ics_field(block, "DTSTART"))
        end = _parse_ics_datetime(_ics_field(block, "DTEND"))
        if not start or not end or end <= start:
            continue
        attendees = [
            line.lower().split("mailto:", 1)[-1].strip()
            for line in re.findall(r"^ATTENDEE[^:\r\n]*:\s*([^\r\n]+)", block, re.IGNORECASE | re.MULTILINE)
            if "@" in line
        ]
        events.append({
            "title": (_ics_field(block, "SUMMARY") or "Meeting").replace("\\,", ",")[:500],
            "start": start,
            "end": end,
            "location": (_ics_field(block, "LOCATION") or "").replace("\\,", ",") or None,
            "attendees": attendees,
        })
    return events


def _normalize_meeting(raw) -> dict | None:
    if not isinstance(raw, dict):
        return None
    try:
        start = datetime.fromisoformat(str(raw.get("start")).replace("Z", "+00:00"))
        end = datetime.fromisoformat(str(raw.get("end")).replace("Z", "+00:00"))
    except (TypeError, ValueError):
        return None
    start = start if start.tzinfo else start.replace(tzinfo=timezone.utc)
    end = end if end.tzinfo else end.replace(tzinfo=timezone.utc)
    if end <= start:
        return None
    attendees = raw.get("attendees") or []
    if isinstance(attendees, str):
        attendees = [attendees]
    return {
        "title": str(raw.get("title") or "Meeting").strip()[:500],
        "start": start,
        "end": end,
        "location": raw.get("location") or None,
        "attendees": [str(a).strip() for a in attendees if a][:50] if isinstance(attendees, list) else [],
    }


def extract_meetings_batch(emails: list[dict]) -> list[dict | None]:
    """Detect at most one meeting per email. Calendar (.ics) data wins over the LLM.

    Each email dict may contain: subject, from_name, from_email, preview, body,
    calendar_text (raw iCalendar from attachments) and email_date (ISO string).
    """
    if not emails:
        return []

    def extract_batch(batch: list[dict]) -> list[dict | None]:
        results: list[dict | None] = []
        needs_llm: list[int] = []
        for index, email in enumerate(batch):
            events = parse_ics_events((email.get("calendar_text") or "") + "\n" + (email.get("body") or ""))
            results.append(events[0] if events else None)
            if not events:
                needs_llm.append(index)
        if not needs_llm:
            return results

        items = "\n".join(
            f"[{j}] Email date: {batch[i].get('email_date', '')}\n"
            f"    From: {batch[i].get('from_name', '')} <{batch[i].get('from_email', '')}>\n"
            f"    Subject: {batch[i].get('subject', '')}\n"
            f"    Body excerpt: {(batch[i].get('body') or batch[i].get('preview') or '')[:1200]}"
            for j, i in enumerate(needs_llm)
        )
        system_prompt = (
            "You extract concretely scheduled meetings/calls/events from emails.\n"
            "Return null for an email unless it has a clear meeting with a specific time.\n"
            "Resolve relative times ('tomorrow 3pm') using the email date. Output timezone-aware "
            "ISO 8601 start/end; infer end from an explicit duration, otherwise assume 30 minutes.\n"
            f"Return ONLY a JSON array of exactly {len(needs_llm)} elements, in order; each null or "
            '{"title": str, "start": iso, "end": iso, "location": str|null, "attendees": [email]}.'
        )
        parsed = _llm_list(system_prompt, f"Extract meetings from these emails:\n\n{items}", len(needs_llm))
        if parsed is not None:
            for j, index in enumerate(needs_llm):
                results[index] = _normalize_meeting(parsed[j])
        return results

    return _in_batches(emails, extract_batch)
