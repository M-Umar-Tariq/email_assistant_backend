"""User profile learned from their emails: communication style, key contacts, topics.

Profiles are cached in MongoDB for a day, per scope (all mailboxes or one mailbox).
"""

import logging
from datetime import datetime, timedelta, timezone

from api.emails.queries import SENT, SPAM, TRASHED
from api.utils.llm import chat_json
from database.db import agent_profiles_col, email_metadata_col

logger = logging.getLogger(__name__)

PROFILE_TTL = timedelta(hours=24)
ALL_SCOPE = "__all__"

EMPTY_PROFILE = {
    "communication_style": {
        "tone": "Not enough data yet", "formality": "unknown", "avg_length": "unknown",
        "greeting_pattern": "", "sign_off_pattern": "",
    },
    "key_contacts": [],
    "topics_and_interests": [],
    "work_patterns": {"peak_hours": "Not enough data", "communication_style": "Not enough data", "priorities": "Not enough data"},
    "personality_traits": [],
    "response_preferences": {"urgency_handling": "Not enough data", "delegation_style": "Not enough data"},
}

_PROMPT = (
    "Analyse these email statistics and samples to describe the mailbox owner. Return JSON with keys: "
    '"communication_style" {tone, formality: formal|semi-formal|casual, avg_length: short|medium|long, '
    "greeting_pattern, sign_off_pattern}, "
    '"key_contacts" [{name, email, relationship: colleague|client|manager|friend|vendor, '
    "interaction_frequency: daily|weekly|monthly, primary_topics: [str]}], "
    '"topics_and_interests" [str], "work_patterns" {peak_hours, communication_style, priorities}, '
    '"personality_traits" [str], "response_preferences" {urgency_handling, delegation_style}. '
    "Only use email addresses that appear in the data."
)


def get_profile(user_id: str, mailbox_id: str | None = None, force_rebuild: bool = False) -> dict:
    scope = mailbox_id or ALL_SCOPE
    if not force_rebuild:
        cached = (agent_profiles_col().find_one({"user_id": user_id}) or {}).get("scopes", {}).get(scope)
        if cached and cached.get("expires_at") and cached["expires_at"] > datetime.now(timezone.utc):
            return _public(user_id, cached)
    return _build(user_id, mailbox_id, scope)


def _base_query(user_id: str, mailbox_id: str | None) -> dict:
    query = {"user_id": user_id, "state": {"$nin": [TRASHED, SPAM]}}
    if mailbox_id:
        query["mailbox_id"] = mailbox_id
    return query


def _statistics(user_id: str, mailbox_id: str | None) -> dict:
    col = email_metadata_col()
    query = _base_query(user_id, mailbox_id)
    received = {**query, "state": {"$ne": SENT}}
    top_senders = col.aggregate([
        {"$match": {**received, "from_email": {"$nin": [None, ""]}}},
        {"$group": {"_id": {"$toLower": "$from_email"}, "name": {"$first": "$from_name"}, "count": {"$sum": 1}}},
        {"$sort": {"count": -1}},
        {"$limit": 15},
    ])
    return {
        "total": col.count_documents(query),
        "unread": col.count_documents({**received, "read": False}),
        "starred": col.count_documents({**query, "starred": True}),
        "top_senders": [{"email": row["_id"], "name": row.get("name") or "", "count": row["count"]} for row in top_senders],
    }


def _samples(user_id: str, mailbox_id: str | None) -> str:
    docs = email_metadata_col().find(
        _base_query(user_id, mailbox_id),
        {"from_name": 1, "from_email": 1, "to": 1, "subject": 1, "date": 1, "preview": 1, "state": 1, "sent_replies": 1},
    ).sort("date", -1).limit(40)
    lines = []
    for doc in docs:
        to = ", ".join(t.get("email", "") for t in doc.get("to") or [] if isinstance(t, dict))
        lines.append(
            f"{'SENT' if doc.get('state') == SENT else 'RECEIVED'} From: {doc.get('from_name', '')} <{doc.get('from_email', '')}> "
            f"→ {to}\nSubject: {doc.get('subject', '')}\nDate: {doc.get('date')}\n{(doc.get('preview') or '')[:300]}"
        )
        for reply in (doc.get("sent_replies") or [])[-2:]:
            lines.append(f"SENT REPLY: {(reply.get('body') or '')[:300]}")
    return "\n---\n".join(lines)


def _build(user_id: str, mailbox_id: str | None, scope: str) -> dict:
    stats = _statistics(user_id, mailbox_id)
    profile = dict(EMPTY_PROFILE)
    if stats["total"]:
        senders = "\n".join(f"- {s['name']} <{s['email']}>: {s['count']} emails" for s in stats["top_senders"])
        try:
            analysed = chat_json(
                "You are an expert at understanding people from their email. Return only JSON.",
                f"{_PROMPT}\n\nSTATISTICS: {stats['total']} emails, {stats['unread']} unread, {stats['starred']} starred.\n"
                f"TOP CONTACTS:\n{senders}\n\nSAMPLES:\n{_samples(user_id, mailbox_id)}",
                temperature=0.3,
            )
            profile.update({key: analysed[key] for key in EMPTY_PROFILE if key in analysed})
        except Exception as exc:
            logger.warning("Profile analysis failed for %s: %s", user_id, exc)

    now = datetime.now(timezone.utc)
    stored = {
        **profile,
        "email_count_analyzed": stats["total"],
        "built_at": now,
        "expires_at": now + (PROFILE_TTL if stats["total"] else timedelta(hours=1)),
    }
    agent_profiles_col().update_one(
        {"user_id": user_id},
        {"$set": {f"scopes.{scope}": stored}, "$setOnInsert": {"user_id": user_id}},
        upsert=True,
    )
    return _public(user_id, stored)


def _public(user_id: str, stored: dict) -> dict:
    return {**{k: v for k, v in stored.items() if k != "expires_at"}, "user_id": user_id}
