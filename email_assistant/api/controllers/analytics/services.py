from datetime import datetime, timedelta, timezone

from api.emails.queries import folder_clauses, received
from api.controllers.settings.services import get_settings
from database.db import email_metadata_col


def _received(user_id: str, mailbox_id: str | None, start: datetime | None = None, end: datetime | None = None) -> dict:
    """Received (not sent) emails, optionally within [start, end)."""
    query: dict = received(user_id, mailbox_id)
    if start or end:
        query["original_date"] = {**({"$gte": start} if start else {}), **({"$lt": end} if end else {})}
    return query


def _pct_change(old: int, new: int) -> str:
    if old == 0:
        return "+100%" if new > 0 else "0%"
    change = (new - old) / old * 100
    return f"{'+' if change >= 0 else ''}{change:.0f}%"


def get_overview(user_id: str, days: int, mailbox_id: str | None = None) -> dict:
    now = datetime.now(timezone.utc)
    start, previous_start = now - timedelta(days=days), now - timedelta(days=2 * days)
    col = email_metadata_col()
    current = col.count_documents(_received(user_id, mailbox_id, start))
    previous = col.count_documents(_received(user_id, mailbox_id, previous_start, start))
    return {"total_received": current, "received_change": _pct_change(previous, current), "period_days": days}


def get_volume(user_id: str, days: int, mailbox_id: str | None = None) -> list[dict]:
    now = datetime.now(timezone.utc)
    first_day = (now - timedelta(days=days - 1)).replace(hour=0, minute=0, second=0, microsecond=0)
    rows = email_metadata_col().aggregate([
        {"$match": _received(user_id, mailbox_id, first_day)},
        {"$group": {"_id": {"$dateToString": {"format": "%Y-%m-%d", "date": "$original_date"}}, "received": {"$sum": 1}}},
    ])
    by_day = {row["_id"]: row["received"] for row in rows}
    return [
        {"date": day.strftime("%a"), "received": by_day.get(day.strftime("%Y-%m-%d"), 0)}
        for day in (first_day + timedelta(days=offset) for offset in range(days))
    ]


def get_top_senders(user_id: str, limit: int, mailbox_id: str | None = None) -> list[dict]:
    rows = email_metadata_col().aggregate([
        {"$match": {"$and": [*folder_clauses(user_id, "inbox", mailbox_id), {"from_email": {"$nin": [None, ""]}}]}},
        {"$group": {"_id": {"$toLower": "$from_email"}, "count": {"$sum": 1}, "name": {"$first": "$from_name"}}},
        {"$sort": {"count": -1}},
        {"$limit": limit},
    ])
    return [{"email": row["_id"], "name": row.get("name") or "", "count": row["count"]} for row in rows]


def get_categories(user_id: str, days: int, mailbox_id: str | None = None) -> list[dict]:
    """How often each of the user's AI labels was applied in the period."""
    names = {rule["name"].lower(): rule["name"] for rule in get_settings(user_id)["ai_label_rules"] if rule.get("name")}
    if not names:
        return []
    start = datetime.now(timezone.utc) - timedelta(days=days)
    rows = email_metadata_col().aggregate([
        {"$match": _received(user_id, mailbox_id, start)},
        {"$unwind": "$labels"},
        {"$group": {"_id": {"$toLower": "$labels"}, "count": {"$sum": 1}}},
        {"$sort": {"count": -1}},
    ])
    return [{"name": names[row["_id"]], "value": row["count"]} for row in rows if row["_id"] in names]


def _distinct_senders(user_id: str, mailbox_id: str | None, start: datetime | None = None, end: datetime | None = None) -> int:
    rows = list(email_metadata_col().aggregate([
        {"$match": {**_received(user_id, mailbox_id, start, end), "from_email": {"$nin": [None, ""]}}},
        {"$group": {"_id": {"$toLower": "$from_email"}}},
        {"$count": "count"},
    ]))
    return rows[0]["count"] if rows else 0


def get_metrics(user_id: str, days: int = 7, mailbox_id: str | None = None) -> dict:
    now = datetime.now(timezone.utc)
    start, previous_start = now - timedelta(days=days), now - timedelta(days=2 * days)
    col = email_metadata_col()
    unread = {"read": False}
    current_received = col.count_documents(_received(user_id, mailbox_id, start))
    previous_received = col.count_documents(_received(user_id, mailbox_id, previous_start, start))
    current_unread = col.count_documents({**_received(user_id, mailbox_id, start), **unread})
    previous_unread = col.count_documents({**_received(user_id, mailbox_id, previous_start, start), **unread})
    senders_now = _distinct_senders(user_id, mailbox_id, start)
    senders_before = _distinct_senders(user_id, mailbox_id, previous_start, start)
    return {
        "total_emails": col.count_documents(_received(user_id, mailbox_id)),
        "unread": col.count_documents({"$and": [*folder_clauses(user_id, "inbox", mailbox_id), unread]}),
        "active_contacts": senders_now or _distinct_senders(user_id, mailbox_id),
        "total_emails_change": _pct_change(previous_received, current_received),
        "unread_change": _pct_change(previous_unread, current_unread),
        "active_contacts_change": _pct_change(senders_before, senders_now),
    }
