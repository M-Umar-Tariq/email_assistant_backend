"""Browsing the mailbox: listing, filtering, counting and opening email."""

import re
from datetime import datetime, timezone

from api.emails.queries import (
    ARCHIVED,
    INBOX,
    SENT,
    SPAM,
    TRASHED,
    folder_clauses,
    folder_query,
    received_since,
    scope,
    start_of_utc_day,
)
from api.emails.serialization import LIST_PROJECTION, iso, serialize_email, serialize_email_detail
from api.emails.store import find_email
from database.db import email_attachments_col, email_metadata_col

INBOX_PRESETS = {
    "today", "today_unread", "today_replied", "today_unreplied",
    "total_unread", "total_replied", "total_unreplied",
}

# Where a person's name may appear, and where free text may appear.
_PEOPLE_FIELDS = ("from_name", "from_email", "to.name", "to.email", "cc.name", "cc.email",
                  "thread_replies.from_name", "thread_replies.from_email", "sent_replies.to")
_TEXT_FIELDS = ("subject", "preview", "body_text", "from_name", "from_email", "to.name", "to.email",
                "attachments.filename", "thread_replies.body", "thread_replies.from_name",
                "thread_replies.from_email", "sent_replies.body")


def get_email(user_id: str, email_id: str) -> dict | None:
    doc = find_email(user_id, email_id)
    return serialize_email_detail(doc) if doc else None


# ── Filtering ────────────────────────────────────────────────────────────────

def _token_regex(token: str) -> dict:
    """Case-insensitive, and ignores punctuation inside words so "ebike" matches "E-Bike"."""
    letters = [character for character in token if character.isalnum()]
    if letters and len(letters) <= 40:
        pattern = "[^a-z0-9]?".join(re.escape(character) for character in letters)
    else:
        pattern = re.escape(token.strip())
    return {"$regex": pattern, "$options": "i"}


def _any_field(fields: tuple[str, ...], token: str) -> dict:
    regex = _token_regex(token)
    return {"$or": [{field: regex} for field in fields]}


def _all_tokens(fields: tuple[str, ...], phrase: str) -> dict | None:
    """Every word of `phrase` must appear somewhere in `fields`."""
    tokens = [token for token in phrase.split() if token.strip()]
    if not tokens:
        return None
    clauses = [_any_field(fields, token) for token in tokens]
    return clauses[0] if len(clauses) == 1 else {"$and": clauses}


def _preset_clauses(preset: str, now: datetime) -> list[dict]:
    clauses = []
    if preset.startswith("today"):
        clauses.append(received_since(start_of_utc_day(now)))
    if preset.endswith("_unread"):
        clauses.append({"read": False})
    elif preset.endswith("_unreplied"):
        clauses.append({"replied_at": None})
    elif preset.endswith("_replied"):
        clauses.append({"replied_at": {"$ne": None}})
    return clauses


def build_list_query(user_id: str, filters: dict) -> dict:
    now = datetime.now(timezone.utc)
    folder = filters.get("folder") or "inbox"
    if filters.get("starred_only") and folder == "inbox":
        folder = "star"  # "my starred email" means all of it, as in Gmail's Starred view
    clauses = folder_clauses(user_id, folder, filters.get("mailbox_id"), now)

    preset = filters.get("inbox_preset")
    if folder == "inbox" and preset in INBOX_PRESETS:
        clauses += _preset_clauses(preset, now)
    elif filters.get("unread_only"):
        clauses.append({"read": False})
    elif filters.get("read_only"):
        clauses.append({"read": True})

    if filters.get("starred_only"):
        clauses.append({"starred": True})
    if filters.get("label"):
        clauses.append({"labels": filters["label"]})
    if filters.get("subject"):
        clauses.append({"subject": {"$regex": re.escape(filters["subject"]), "$options": "i"}})
    if filters.get("from_email"):
        clauses.append(_any_field(("from_email", "from_name"), filters["from_email"]))
    if filters.get("date_from") or filters.get("date_to"):
        date_range = {}
        if filters.get("date_from"):
            date_range["$gte"] = filters["date_from"]
        if filters.get("date_to"):
            date_range["$lte"] = filters["date_to"]
        clauses.append({"date": date_range})
    if filters.get("has_attachment") is not None:
        clauses.append({"has_attachment": True} if filters["has_attachment"]
                       else {"has_attachment": {"$ne": True}})
    if filters.get("attachment_filename"):
        clauses.append({"attachments.filename": {
            "$regex": re.escape(filters["attachment_filename"]), "$options": "i"}})

    people = [_any_field(_PEOPLE_FIELDS, name) for name in filters.get("participants") or [] if name.strip()]
    if people:
        clauses.append({"$or": people} if filters.get("participants_match") == "any" else {"$and": people})
    if filters.get("keywords"):
        keywords = _all_tokens(_TEXT_FIELDS, filters["keywords"])
        if keywords:
            clauses.append(keywords)
    phrases = [clause for clause in
               (_all_tokens(_TEXT_FIELDS, phrase) for phrase in filters.get("keywords_any") or []) if clause]
    if phrases:
        clauses.append({"$or": phrases})
    return {"$and": clauses}


def list_emails(user_id: str, filters: dict, limit: int = 50, offset: int = 0) -> dict:
    query = build_list_query(user_id, filters)
    col = email_metadata_col()
    docs = col.aggregate([
        {"$match": query},
        {"$sort": {"date": -1}},
        {"$skip": offset},
        {"$limit": limit},
        {"$addFields": {"thread_count": {"$add": [
            1,
            {"$size": {"$ifNull": ["$thread_replies", []]}},
            {"$size": {"$ifNull": ["$sent_replies", []]}},
        ]}}},
        {"$project": dict(LIST_PROJECTION)},
    ])
    return {"emails": [serialize_email(doc) for doc in docs], "total": col.count_documents(query)}


# ── Counters ─────────────────────────────────────────────────────────────────

def email_stats(user_id: str, mailbox_id: str | None = None) -> dict:
    """Inbox totals plus today's, in a single aggregation."""
    now = datetime.now(timezone.utc)
    today = start_of_utc_day(now)
    is_today = {"$gte": [{"$ifNull": ["$original_date", "$date"]}, today]}
    is_replied = {"$ne": [{"$ifNull": ["$replied_at", None]}, None]}
    replies = {"$ifNull": ["$reply_count", 0]}

    def total(condition, value=1):
        return {"$sum": {"$cond": [condition, value, 0]}}

    rows = list(email_metadata_col().aggregate([
        {"$match": folder_query(user_id, "inbox", mailbox_id, now)},
        {"$group": {
            "_id": None,
            "grand_total": {"$sum": 1},
            "total_unread": total({"$eq": ["$read", False]}),
            "total_replied": total(is_replied),
            "total_replies_sent": {"$sum": replies},
            "today_total": total(is_today),
            "today_unread": total({"$and": [is_today, {"$eq": ["$read", False]}]}),
            "today_replied": total({"$and": [is_today, is_replied]}),
            "today_replies_sent": total(is_today, replies),
        }},
    ]))
    stats = rows[0] if rows else {}
    totals = {key: int(stats.get(key, 0)) for key in (
        "grand_total", "total_unread", "total_replied", "total_replies_sent",
        "today_total", "today_unread", "today_replied", "today_replies_sent",
    )}
    totals["total_unreplied"] = totals["grand_total"] - totals["total_replied"]
    totals["today_unreplied"] = totals["today_total"] - totals["today_replied"]
    return totals


def folder_counts(user_id: str, mailbox_id: str | None = None) -> dict:
    """Message count per virtual folder, in a single aggregation."""
    now = datetime.now(timezone.utc)
    not_deleted = {"$not": {"$in": ["$state", [TRASHED, SPAM]]}}
    snoozed = {"$gt": [{"$ifNull": ["$snoozed_until", None]}, now]}
    in_inbox = {"$and": [{"$eq": ["$state", INBOX]}, {"$not": snoozed}]}

    def total(condition):
        return {"$sum": {"$cond": [condition, 1, 0]}}

    rows = list(email_metadata_col().aggregate([
        {"$match": scope(user_id, mailbox_id)},
        {"$group": {
            "_id": None,
            "inbox_total": total(in_inbox),
            "inbox": total({"$and": [in_inbox, {"$eq": ["$read", False]}]}),
            "sent": total({"$eq": ["$state", SENT]}),
            "trash": total({"$eq": ["$state", TRASHED]}),
            "spam": total({"$eq": ["$state", SPAM]}),
            "archive": total({"$eq": ["$state", ARCHIVED]}),
            "star": total({"$and": [{"$eq": ["$starred", True]}, not_deleted]}),
            "snoozed": total({"$and": [{"$eq": ["$state", INBOX]}, snoozed]}),
        }},
    ]))
    counts = rows[0] if rows else {}
    return {key: int(counts.get(key, 0))
            for key in ("inbox", "inbox_total", "sent", "trash", "archive", "star", "spam", "snoozed")}


def unique_senders(user_id: str, mailbox_id: str | None = None) -> dict:
    rows = email_metadata_col().aggregate([
        {"$match": {"$and": [*folder_clauses(user_id, "inbox", mailbox_id),
                             {"from_email": {"$nin": [None, ""]}}]}},
        {"$sort": {"date": -1}},
        {"$group": {
            "_id": {"$toLower": "$from_email"},
            "from_email": {"$first": "$from_email"},
            "from_name": {"$first": "$from_name"},
            "count": {"$sum": 1},
            "last_date": {"$first": "$date"},
        }},
        {"$sort": {"count": -1}},
    ])
    senders = [
        {
            "from_email": row["from_email"],
            "from_name": row.get("from_name") or row["from_email"],
            "count": row["count"],
            "last_date": iso(row.get("last_date")),
        }
        for row in rows
    ]
    return {"unique_senders_count": len(senders), "senders": senders}


# ── Attachments ──────────────────────────────────────────────────────────────

def get_attachment(user_id: str, email_id: str, index: int) -> dict | None:
    if not email_metadata_col().find_one({"_id": email_id, "user_id": user_id}, {"_id": 1}):
        return None
    return email_attachments_col().find_one({"email_id": email_id, "index": index})
