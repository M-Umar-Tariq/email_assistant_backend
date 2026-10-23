"""Admin dashboard data and user management."""

import re
from datetime import datetime, timedelta, timezone

from bson import ObjectId
from bson.errors import InvalidId

from api.authentication import find_user, user_is_admin
from api.utils.vector_store import delete_chunks
from database.db import (
    agent_profiles_col,
    email_bodies_col,
    deleted_messages_col,
    email_attachments_col,
    email_metadata_col,
    feedback_col,
    get_db,
    get_qdrant,
    mailboxes_col,
    meetings_col,
    refresh_tokens_col,
    user_settings_col,
    users_col,
)

SYNC_STATUSES = ("synced", "syncing", "pending", "error", "cancelled")


def _users_by_id(user_ids) -> dict[str, dict]:
    object_ids = []
    for user_id in set(user_ids):
        try:
            object_ids.append(ObjectId(user_id))
        except (InvalidId, TypeError):
            continue
    return {str(doc["_id"]): doc for doc in users_col().find({"_id": {"$in": object_ids}})}


def _user_summary(doc: dict) -> dict:
    return {
        "id": str(doc["_id"]),
        "email": doc["email"],
        "name": doc.get("name", ""),
        "timezone": doc.get("timezone", "UTC"),
        "created_at": doc.get("created_at"),
        "updated_at": doc.get("updated_at"),
        "is_admin": user_is_admin(doc),
        "disabled": bool(doc.get("disabled")),
    }


def _mailbox_row(mailbox: dict) -> dict:
    mailbox_id = str(mailbox["_id"])
    scope = {"user_id": mailbox.get("user_id"), "mailbox_id": mailbox_id}
    return {
        "id": mailbox_id,
        "name": mailbox.get("name", ""),
        "email": mailbox.get("email", ""),
        "color": mailbox.get("color", "#3b82f6"),
        "sync_status": mailbox.get("sync_status", ""),
        "last_sync_at": mailbox.get("last_sync_at"),
        "created_at": mailbox.get("created_at"),
        "email_count": email_metadata_col().count_documents(scope),
        "unread": email_metadata_col().count_documents({**scope, "read": False}),
    }


def _regex(text: str) -> dict:
    return {"$regex": re.escape(text.strip()), "$options": "i"}


def _page(page: int, limit: int) -> tuple[int, int, int]:
    page, limit = max(1, page), min(max(1, limit), 100)
    return page, limit, (page - 1) * limit


def _daily_counts(collection, field: str, days: int = 7) -> list[dict]:
    today = datetime.now(timezone.utc).replace(hour=0, minute=0, second=0, microsecond=0)
    rows = []
    for offset in range(days - 1, -1, -1):
        day = today - timedelta(days=offset)
        rows.append({
            "date": day.strftime("%Y-%m-%d"),
            "count": collection.count_documents({field: {"$gte": day, "$lt": day + timedelta(days=1)}}),
        })
    return rows


def _qdrant_ok() -> bool:
    try:
        get_qdrant().get_collections()
        return True
    except Exception:
        return False


def get_stats() -> dict:
    try:
        get_db().command("ping")
        mongo_ok = True
    except Exception:
        mongo_ok = False

    now = datetime.now(timezone.utc)
    users, mailboxes, emails = users_col(), mailboxes_col(), email_metadata_col()
    total_users, total_mailboxes, total_emails = (
        users.count_documents({}), mailboxes.count_documents({}), emails.count_documents({}),
    )

    top_user_rows = list(emails.aggregate([{"$group": {"_id": "$user_id", "count": {"$sum": 1}}},
                                           {"$sort": {"count": -1}}, {"$limit": 5}]))
    top_mailbox_rows = list(emails.aggregate([{"$group": {"_id": "$mailbox_id", "count": {"$sum": 1}}},
                                              {"$sort": {"count": -1}}, {"$limit": 5}]))
    mailbox_docs = {}
    for row in top_mailbox_rows:
        try:
            doc = mailboxes.find_one({"_id": ObjectId(row["_id"])})
        except (InvalidId, TypeError):
            doc = None
        mailbox_docs[row["_id"]] = doc or {}
    owners = _users_by_id([row["_id"] for row in top_user_rows] +
                          [doc.get("user_id") for doc in mailbox_docs.values() if doc.get("user_id")])

    feedback = feedback_col()
    by_category = {category: feedback.count_documents({"category": category}) for category in ("general", "idea", "bug")}
    by_category["other"] = feedback.count_documents({"category": {"$nin": ["general", "idea", "bug"]}})

    return {
        "mongodb_ok": mongo_ok,
        "qdrant_ok": _qdrant_ok(),
        "users": total_users,
        "mailboxes": total_mailboxes,
        "emails_indexed": total_emails,
        "attachments": email_attachments_col().count_documents({}),
        "agent_profiles": agent_profiles_col().count_documents({}),
        "meetings": meetings_col().count_documents({}),
        "feedback_submissions": feedback.count_documents({}),
        "active_sessions": refresh_tokens_col().count_documents({"expires_at": {"$gte": now}}),
        "signups_today": users.count_documents({"created_at": {"$gte": now.replace(hour=0, minute=0, second=0, microsecond=0)}}),
        "signups_week": users.count_documents({"created_at": {"$gte": now - timedelta(days=7)}}),
        "sync_statuses": {status: mailboxes.count_documents({"sync_status": status}) for status in SYNC_STATUSES},
        "daily_signups": _daily_counts(users, "created_at"),
        "daily_email_volume": _daily_counts(emails, "original_date"),
        "top_users": [
            {
                "user_id": row["_id"],
                "email": owners.get(row["_id"], {}).get("email", "unknown"),
                "name": owners.get(row["_id"], {}).get("name", "unknown"),
                "email_count": row["count"],
            }
            for row in top_user_rows
        ],
        "top_mailboxes": [
            {
                "id": str(row["_id"] or ""),
                "name": mailbox_docs[row["_id"]].get("name", "—"),
                "email": mailbox_docs[row["_id"]].get("email", "—"),
                "user_id": mailbox_docs[row["_id"]].get("user_id", ""),
                "user_email": owners.get(mailbox_docs[row["_id"]].get("user_id"), {}).get("email", "unknown"),
                "email_count": row["count"],
            }
            for row in top_mailbox_rows
        ],
        "engagement": {
            "read": emails.count_documents({"read": True}),
            "unread": emails.count_documents({"read": False}),
            "starred": emails.count_documents({"starred": True}),
        },
        "averages": {
            "emails_per_user": round(total_emails / max(total_users, 1), 1),
            "mailboxes_per_user": round(total_mailboxes / max(total_users, 1), 2),
            "emails_per_mailbox": round(total_emails / max(total_mailboxes, 1), 1),
        },
        "users_disabled": users.count_documents({"disabled": True}),
        "users_admin_flag": users.count_documents({"is_admin": True}),
        "feedback_by_category": by_category,
        "meetings_conflicting": meetings_col().count_documents({"conflict": True}),
    }


def get_recent_activity(limit: int = 30) -> list[dict]:
    registrations = list(users_col().find().sort("created_at", -1).limit(limit))
    new_mailboxes = list(mailboxes_col().find().sort("created_at", -1).limit(limit))
    syncs = list(mailboxes_col().find({"last_sync_at": {"$ne": None}}).sort("last_sync_at", -1).limit(limit))
    feedback = list(feedback_col().find().sort("created_at", -1).limit(limit))
    owners = _users_by_id([d.get("user_id") for d in new_mailboxes + syncs + feedback if d.get("user_id")])

    def owner_email(doc):
        return owners.get(doc.get("user_id"), {}).get("email", "unknown")

    events = [
        {"type": "user_registered", "timestamp": d.get("created_at"), "user_email": d["email"],
         "user_name": d.get("name", ""), "user_id": str(d["_id"])}
        for d in registrations
    ] + [
        {"type": "mailbox_added", "timestamp": d.get("created_at"), "mailbox_name": d.get("name", ""),
         "mailbox_email": d.get("email", ""), "user_email": owner_email(d), "user_id": d.get("user_id", "")}
        for d in new_mailboxes
    ] + [
        {"type": "sync_completed", "timestamp": d.get("last_sync_at"), "mailbox_name": d.get("name", ""),
         "mailbox_email": d.get("email", ""), "sync_status": d.get("sync_status", ""),
         "user_email": owner_email(d), "user_id": d.get("user_id", "")}
        for d in syncs
    ] + [
        {"type": "feedback_submitted", "timestamp": d.get("created_at"), "user_id": d.get("user_id", ""),
         "user_email": owner_email(d), "category": d.get("category", "general"),
         "message_preview": (d.get("message") or "")[:160] + ("…" if len(d.get("message") or "") > 160 else ""),
         "feedback_id": d.get("_id")}
        for d in feedback
    ]
    oldest = datetime.min.replace(tzinfo=timezone.utc)
    events.sort(key=lambda e: e.get("timestamp") or oldest, reverse=True)
    return events[:limit]


def list_all_mailboxes(q: str | None, sync_status: str | None, page: int, limit: int) -> dict:
    page, limit, skip = _page(page, limit)
    query: dict = {}
    if q and q.strip():
        query["$or"] = [{"email": _regex(q)}, {"name": _regex(q)}]
    if sync_status:
        query["sync_status"] = sync_status
    docs = list(mailboxes_col().find(query).sort("created_at", -1).skip(skip).limit(limit))
    owners = _users_by_id([d.get("user_id") for d in docs])
    rows = [
        {
            **_mailbox_row(doc),
            "user_id": doc.get("user_id", ""),
            "user_email": owners.get(doc.get("user_id"), {}).get("email", "unknown"),
            "user_name": owners.get(doc.get("user_id"), {}).get("name", "unknown"),
        }
        for doc in docs
    ]
    return {"mailboxes": rows, "total": mailboxes_col().count_documents(query), "page": page, "limit": limit}


def list_feedback(q: str | None, category: str | None, page: int, limit: int) -> dict:
    page, limit, skip = _page(page, limit)
    query: dict = {}
    if category and category.strip().lower() != "all":
        query["category"] = category.strip().lower()
    if q and q.strip():
        query["message"] = _regex(q)
    docs = list(feedback_col().find(query).sort("created_at", -1).skip(skip).limit(limit))
    owners = _users_by_id([d.get("user_id") for d in docs])
    rows = [
        {
            "id": str(doc["_id"]),
            "user_id": doc.get("user_id", ""),
            "user_email": owners.get(doc.get("user_id"), {}).get("email", "—"),
            "user_name": owners.get(doc.get("user_id"), {}).get("name", "—"),
            "category": doc.get("category", "general"),
            "message": doc.get("message", ""),
            "created_at": doc.get("created_at"),
        }
        for doc in docs
    ]
    return {"feedback": rows, "total": feedback_col().count_documents(query), "page": page, "limit": limit}


def list_users(q: str | None, page: int, limit: int) -> dict:
    page, limit, skip = _page(page, limit)
    query: dict = {}
    if q and q.strip():
        query["$or"] = [{"email": _regex(q)}, {"name": _regex(q)}]
    rows = []
    for doc in users_col().find(query).sort("created_at", -1).skip(skip).limit(limit):
        user_id = str(doc["_id"])
        rows.append({
            **_user_summary(doc),
            "mailbox_count": mailboxes_col().count_documents({"user_id": user_id}),
            "email_count": email_metadata_col().count_documents({"user_id": user_id}),
        })
    return {"users": rows, "total": users_col().count_documents(query), "page": page, "limit": limit}


def get_user_detail(user_id: str) -> dict | None:
    doc = find_user(user_id)
    if not doc:
        return None
    settings = user_settings_col().find_one({"user_id": user_id}, {"_id": 0})
    emails = email_metadata_col()
    return {
        "user": {
            **_user_summary(doc),
            "mailbox_count": mailboxes_col().count_documents({"user_id": user_id}),
            "email_count": emails.count_documents({"user_id": user_id}),
        },
        "settings": settings,
        "mailboxes": [_mailbox_row(mb) for mb in mailboxes_col().find({"user_id": user_id}).sort("created_at", -1)],
        "attachment_count": email_attachments_col().count_documents({"user_id": user_id}),
        "has_agent_profile": agent_profiles_col().count_documents({"user_id": user_id}, limit=1) > 0,
        "email_stats": {
            "total_read": emails.count_documents({"user_id": user_id, "read": True}),
            "total_unread": emails.count_documents({"user_id": user_id, "read": False}),
            "total_starred": emails.count_documents({"user_id": user_id, "starred": True}),
        },
    }


def patch_user(user_id: str, changes: dict) -> dict | None:
    doc = find_user(user_id)
    if not doc:
        return None
    if changes:
        users_col().update_one({"_id": doc["_id"]}, {"$set": {**changes, "updated_at": datetime.now(timezone.utc)}})
        if changes.get("disabled"):
            refresh_tokens_col().delete_many({"user_id": user_id})
    return _user_summary(find_user(user_id))


def delete_user(user_id: str) -> bool:
    """Delete a user and every record that belongs to them (MongoDB and Qdrant)."""
    doc = find_user(user_id)
    if not doc:
        return False
    for collection in (email_metadata_col, email_attachments_col, email_bodies_col, deleted_messages_col,
                       mailboxes_col, user_settings_col, agent_profiles_col, refresh_tokens_col,
                       meetings_col, feedback_col):
        collection().delete_many({"user_id": user_id})
    delete_chunks(user_id)
    users_col().delete_one({"_id": doc["_id"]})
    return True
