
"""Enrich newly stored emails using AI.

Features:
- Assign automatic labels
- Classify email priority
- Detect upcoming meetings
- Generate and store search vectors
"""

import logging
import re
from datetime import datetime, timedelta, timezone

from api.controllers.settings.services import get_label_rules

from api.controllers.assistant.classify import (
    assign_labels_batch,
    classify_emails_batch,
    extract_meetings_batch,
)

from api.controllers.assistant.vector_store import index_emails
from database.db import email_metadata_col


# --------------------------------------------------
# Configuration & Heuristic Regexes
# --------------------------------------------------

logger = logging.getLogger(__name__)

RECENT_WINDOW = timedelta(days=1)

# Senders that are automated, marketing, or no-reply
_AUTOMATED_SENDER_RE = re.compile(
    r"(?:^|@)(?:noreply|no-reply|donotreply|notifications?|alerts?|mailer-daemon|"
    r"bounce|newsletters?|marketing|promo(?:tions?)?|billing|invoicing|automated|updates?|digest)@",
    re.IGNORECASE,
)

# Subjects indicating automated OTP, verification, or security alerts
_AUTH_SECURITY_RE = re.compile(
    r"\b(?:verification code|one[- ]time password|otp|security code|login code|"
    r"access code|two[- ]factor|2fa|password reset|reset your password|"
    r"confirm your email|verify your account|security alert|new sign-in|new login)\b",
    re.IGNORECASE,
)

# Subjects indicating receipts, newsletters, or order updates
_NEWSLETTER_RECEIPT_RE = re.compile(
    r"\b(?:unsubscribe|weekly digest|monthly digest|receipt for|your order #|"
    r"order confirmation|payment confirmation|statement for|billing statement|view in browser)\b",
    re.IGNORECASE,
)

# Signals indicating a potential meeting or scheduling conversation
_MEETING_KEYWORDS_RE = re.compile(
    r"\b(?:meet|meeting|call|zoom|teams|google meet|webex|schedule|scheduled|"
    r"reschedule|interview|calendar|appointment|catch[- ]up|sync[- ]up|demo|huddle|discussion)\b",
    re.IGNORECASE,
)

_MEETING_TIME_RE = re.compile(
    r"\b(?:\d{1,2}(?::\d{2})?\s*(?:am|pm)|tomorrow|today|next week|"
    r"monday|tuesday|wednesday|thursday|friday)\b",
    re.IGNORECASE,
)


# --------------------------------------------------
# Heuristic Helpers (Token & Latency Optimizations)
# --------------------------------------------------

def _heuristic_priority(doc: dict) -> str | None:
    """Pre-classify obvious automated/transactional emails as 'low' priority.

    Avoids unnecessary LLM calls during synchronization for newsletters,
    verification codes, receipts, and no-reply notifications.
    """
    from_email = (doc.get("from_email") or "").strip().lower()
    from_name = (doc.get("from_name") or "").strip().lower()
    subject = (doc.get("subject") or "").strip().lower()
    preview = (doc.get("preview") or "")[:200].strip().lower()

    # Rule 1: Automated or no-reply senders
    if _AUTOMATED_SENDER_RE.search(from_email):
        return "low"
    if "no reply" in from_name or "do not reply" in from_name or "mailer daemon" in from_name:
        return "low"

    # Rule 2: OTP, verification codes, and security alerts
    if _AUTH_SECURITY_RE.search(subject) or _AUTH_SECURITY_RE.search(preview):
        return "low"

    # Rule 3: Newsletters, receipts, invoices, statements
    if _NEWSLETTER_RECEIPT_RE.search(subject) or _NEWSLETTER_RECEIPT_RE.search(preview):
        return "low"

    # No confident heuristic rule matched -> defer to LLM
    return None


def _has_meeting_signals(doc: dict, calendar_text: str | None) -> bool:
    """Check whether an email contains calendar data or meeting keywords.

    Skips running meeting extraction models on non-meeting emails.
    """
    # Direct ICS/calendar payload
    if calendar_text and calendar_text.strip():
        return True

    subject = (doc.get("subject") or "").strip()
    preview = (doc.get("preview") or "")
    body_head = (doc.get("body_text") or "")[:1500]
    sample = f"{subject}\n{preview}\n{body_head}"

    # Check for meeting keywords and optional time signals
    if _MEETING_KEYWORDS_RE.search(sample):
        return True

    return False


# --------------------------------------------------
# Check Whether an Email Is Recent
# --------------------------------------------------

def _is_recent(doc: dict, now: datetime) -> bool:
    """Check whether an email is within the last 24 hours."""

    date = doc.get("original_date") or doc.get("date")

    return bool(date) and date >= now - RECENT_WINDOW


# --------------------------------------------------
# Enrich Newly Stored Emails
# --------------------------------------------------

def enrich_new_emails(
    user_id: str,
    docs: list[dict],
    calendar_texts: dict[str, str],
) -> None:
    """Apply AI enrichment to newly stored emails.

    calendar_texts maps email IDs to their raw iCalendar text.
    """

    # Stop when no emails are provided
    if not docs:
        return

    now = datetime.now(timezone.utc)

    # Prepare updates for each email
    updates: dict[str, dict] = {
        doc["_id"]: {}
        for doc in docs
    }

    # --------------------------------------------------
    # Step 1: Assign Automatic Labels
    # --------------------------------------------------

    rules = get_label_rules(user_id)

    if rules:

        labels_list = assign_labels_batch(
            docs,
            rules,
        )

        for doc, labels in zip(docs, labels_list):

            if labels:
                updates[doc["_id"]]["labels"] = labels

    # --------------------------------------------------
    # Step 2: Classify Recent Email Priorities (with Heuristic Pre-Filtering)
    # --------------------------------------------------

    recent = [
        doc
        for doc in docs
        if _is_recent(doc, now)
    ]

    # Pre-filter obvious automated/newsletter/receipt emails with rule-based heuristics
    needs_classification = []
    for doc in recent:
        heuristic_priority = _heuristic_priority(doc)
        if heuristic_priority:
            updates[doc["_id"]]["priority"] = heuristic_priority
        else:
            needs_classification.append(doc)

    # Only invoke LLM for ambiguous or human correspondence emails
    if needs_classification:
        priorities = classify_emails_batch(
            needs_classification,
            user_id=user_id,
        )

        for doc, priority in zip(needs_classification, priorities):
            updates[doc["_id"]]["priority"] = priority

    # --------------------------------------------------
    # Step 3: Find Emails for Meeting Detection (Filtered by Signals)
    # --------------------------------------------------

    meeting_candidates = []

    for doc in docs:
        is_recent = _is_recent(doc, now)
        calendar_text = calendar_texts.get(doc["_id"], "")

        if (is_recent or calendar_text) and _has_meeting_signals(doc, calendar_text):
            meeting_candidates.append(doc)

    # --------------------------------------------------
    # Step 4 & 5: Detect Upcoming Meetings (If Candidates Found)
    # --------------------------------------------------

    if meeting_candidates:
        meeting_inputs = []

        for doc in meeting_candidates:
            meeting_input = {
                **doc,
                "body": (doc.get("body_text") or "")[:2500],
                "calendar_text": calendar_texts.get(
                    doc["_id"],
                    "",
                ),
                "email_date": (
                    doc.get("date") or now
                ).isoformat(),
            }
            meeting_inputs.append(meeting_input)

        meetings = extract_meetings_batch(meeting_inputs)

        for doc, meeting in zip(meeting_candidates, meetings):
            # Only save meetings that end in the future
            if meeting and meeting["end"] > now:
                updates[doc["_id"]]["detected_meeting"] = meeting
                updates[doc["_id"]]["meeting_status"] = "pending"

    # --------------------------------------------------
    # Step 6: Index Emails in Vector Database
    # --------------------------------------------------

    try:
        # Generate embeddings and store in Qdrant
        index_emails(docs)

        # Mark emails as indexed
        for doc in docs:
            updates[doc["_id"]]["vector_indexed"] = True

    except Exception as exc:
        logger.warning(
            "Vector indexing failed for %d emails: %s",
            len(docs),
            exc,
        )

    # --------------------------------------------------
    # Step 7: Save Enrichment Results in MongoDB
    # --------------------------------------------------

    collection = email_metadata_col()

    for email_id, fields in updates.items():

        # Skip emails without updates
        if not fields:
            continue

        collection.update_one(
            {"_id": email_id},
            {"$set": fields},
        )
