"""AI enrichment of newly stored emails: labels, priority, detected meetings and search vectors."""

import logging
from datetime import datetime, timedelta, timezone

from api.controllers.settings.services import get_label_rules
from api.utils.classify import assign_labels_batch, classify_emails_batch, extract_meetings_batch
from api.utils.vector_store import index_emails
from database.db import email_metadata_col

logger = logging.getLogger(__name__)

# Priority and LLM meeting detection only run on recent mail to keep LLM costs bounded.
RECENT_WINDOW = timedelta(days=1)


def _is_recent(doc: dict, now: datetime) -> bool:
    date = doc.get("original_date") or doc.get("date")
    return bool(date) and date >= now - RECENT_WINDOW


def enrich_new_emails(user_id: str, docs: list[dict], calendar_texts: dict[str, str]) -> None:
    """`calendar_texts` maps email _id -> raw iCalendar text found in that email."""
    if not docs:
        return
    now = datetime.now(timezone.utc)
    updates: dict[str, dict] = {doc["_id"]: {} for doc in docs}

    rules = get_label_rules(user_id)
    if rules:
        for doc, labels in zip(docs, assign_labels_batch(docs, rules)):
            if labels:
                updates[doc["_id"]]["labels"] = labels

    recent = [doc for doc in docs if _is_recent(doc, now)]
    for doc, priority in zip(recent, classify_emails_batch(recent, user_id=user_id)):
        updates[doc["_id"]]["priority"] = priority

    meeting_candidates = [doc for doc in docs if _is_recent(doc, now) or calendar_texts.get(doc["_id"])]
    meeting_inputs = [
        {
            **doc,
            "body": (doc.get("body_text") or "")[:2500],
            "calendar_text": calendar_texts.get(doc["_id"], ""),
            "email_date": (doc.get("date") or now).isoformat(),
        }
        for doc in meeting_candidates
    ]
    for doc, meeting in zip(meeting_candidates, extract_meetings_batch(meeting_inputs)):
        if meeting and meeting["end"] > now:
            updates[doc["_id"]]["detected_meeting"] = meeting
            updates[doc["_id"]]["meeting_status"] = "pending"

    try:
        index_emails(docs)
        for doc in docs:
            updates[doc["_id"]]["vector_indexed"] = True
    except Exception as exc:
        logger.warning("Vector indexing failed for %d emails: %s", len(docs), exc)

    col = email_metadata_col()
    for email_id, fields in updates.items():
        if fields:
            col.update_one({"_id": email_id}, {"$set": fields})
