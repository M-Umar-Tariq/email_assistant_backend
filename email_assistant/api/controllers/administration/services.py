import re
from datetime import datetime, timezone
from api.controllers.administration import dal
from api.controllers.authentication.jwt import user_is_admin
from utils.common import build_error, ErrorCode

# Constants
SYNC_STATUSES = ("synced", "syncing", "pending", "error", "cancelled")
DEFAULT_PAGE_SIZE = 20
MAX_PAGE_SIZE = 100
DEFAULT_ACTIVITY_EVENTS = 30
MAX_ACTIVITY_EVENTS = 100
FEEDBACK_PREVIEW_LENGTH = 160
DASHBOARD_DAYS = 7
TOP_ROWS = 5


# --------------------------------------------------
# Helper Functions
# --------------------------------------------------

def _user_summary(doc: dict) -> dict:
    return {
        "id": str(doc.get("_id", "")),
        "email": doc.get("email", ""),
        "name": doc.get("name", ""),
        "timezone": doc.get("timezone", "UTC"),
        "created_at": doc.get("created_at"),
        "updated_at": doc.get("updated_at"),
        "is_admin": user_is_admin(doc),
        "disabled": bool(doc.get("disabled")),
    }


def _mailbox_row(mailbox: dict) -> dict:
    mailbox_id = str(mailbox.get("_id", ""))
    user_id = str(mailbox.get("user_id") or "")

    email_count, unread = dal.mailbox_email_counts(
        user_id if user_id else None,
        mailbox_id,
    )

    return {
        "id": mailbox_id,
        "name": mailbox.get("name", ""),
        "email": mailbox.get("email", ""),
        "color": mailbox.get("color", "#3b82f6"),
        "sync_status": mailbox.get("sync_status", ""),
        "last_sync_at": mailbox.get("last_sync_at"),
        "created_at": mailbox.get("created_at"),
        "email_count": email_count,
        "unread": unread,
    }


def _preview(message: str | None) -> str:
    text = message or ""

    suffix = "…" if len(text) > FEEDBACK_PREVIEW_LENGTH else ""

    return text[:FEEDBACK_PREVIEW_LENGTH] + suffix


def _event_timestamp_key(event: dict) -> float:
    ts = event.get("timestamp")
    if isinstance(ts, datetime):
        if ts.tzinfo is None:
            ts = ts.replace(tzinfo=timezone.utc)
        return ts.timestamp()
    if isinstance(ts, str):
        try:
            dt = datetime.fromisoformat(ts.replace("Z", "+00:00"))
            return dt.timestamp()
        except Exception:
            return float("-inf")
    if isinstance(ts, (int, float)):
        return float(ts)
    return float("-inf")


def _regex(text: str) -> dict:
    return {
        "$regex": re.escape(text.strip()),
        "$options": "i",
    }


def _page(page: int, limit: int) -> tuple[int, int, int]:
    page = max(1, page)
    limit = min(max(1, limit), MAX_PAGE_SIZE)
    skip = (page - 1) * limit

    return page, limit, skip


# --------------------------------------------------
# Dashboard Statistics
# --------------------------------------------------

def get_stats() -> dict:
    now = datetime.now(timezone.utc)

    raw = dal.fetch_stats_data(
        now,
        DASHBOARD_DAYS,
        TOP_ROWS,
        SYNC_STATUSES,
    )

    total_users = raw["total_users"]
    total_mailboxes = raw["total_mailboxes"]
    total_emails = raw["total_emails"]

    owners = raw["owners"]
    mailbox_docs = raw["mailbox_docs"]

    # Top users
    top_users = []

    for row in raw["top_user_rows"]:
        user_id = str(row["_id"]) if row.get("_id") is not None else ""
        owner = owners.get(user_id, {})

        top_users.append({
            "user_id": user_id,
            "email": owner.get("email", "unknown"),
            "name": owner.get("name", "unknown"),
            "email_count": row.get("count", 0),
        })

    # Top mailboxes
    top_mailboxes = []

    for row in raw["top_mailbox_rows"]:
        raw_mailbox_id = row.get("_id")
        mailbox_id = str(raw_mailbox_id) if raw_mailbox_id is not None else ""
        mailbox = mailbox_docs.get(raw_mailbox_id) or mailbox_docs.get(mailbox_id) or {}
        owner_id = str(mailbox.get("user_id") or "")
        owner = owners.get(owner_id, {})

        top_mailboxes.append({
            "id": mailbox_id,
            "name": mailbox.get("name", "—"),
            "email": mailbox.get("email", "—"),
            "user_id": owner_id,
            "user_email": owner.get("email", "unknown"),
            "email_count": row.get("count", 0),
        })

    # Averages
    averages = {
        "emails_per_user": round(
            total_emails / max(total_users, 1), 1
        ),
        "mailboxes_per_user": round(
            total_mailboxes / max(total_users, 1), 2
        ),
        "emails_per_mailbox": round(
            total_emails / max(total_mailboxes, 1), 1
        ),
    }

    return {
        "mongodb_ok": dal.mongodb_ok(),
        "qdrant_ok": dal.qdrant_ok(),

        "users": total_users,
        "mailboxes": total_mailboxes,
        "emails_indexed": total_emails,

        "attachments": raw["attachments"],
        "agent_profiles": raw["agent_profiles"],
        "meetings": raw["meetings"],
        "feedback_submissions": raw["feedback_submissions"],

        "active_sessions": raw["active_sessions"],
        "signups_today": raw["signups_today"],
        "signups_week": raw["signups_week"],

        "sync_statuses": raw["sync_statuses"],
        "daily_signups": raw["daily_signups"],
        "daily_email_volume": raw["daily_email_volume"],

        "top_users": top_users,
        "top_mailboxes": top_mailboxes,

        "engagement": raw["engagement"],
        "averages": averages,

        "users_disabled": raw["users_disabled"],
        "users_admin_flag": raw["users_admin_flag"],

        "feedback_by_category": raw["feedback_by_category"],
        "meetings_conflicting": raw["meetings_conflicting"],
    }


# --------------------------------------------------
# Recent Activity
# --------------------------------------------------

def get_recent_activity(
    limit: int = DEFAULT_ACTIVITY_EVENTS,
) -> list[dict]:

    registrations, new_mailboxes, syncs, feedback, owners = (
        dal.fetch_recent_activity_records(limit)
    )

    def owner_email(doc):
        return owners.get(
            str(doc.get("user_id") or ""), {}
        ).get("email", "unknown")

    events = []

    # User registrations
    for doc in registrations:
        events.append({
            "type": "user_registered",
            "timestamp": doc.get("created_at"),
            "user_email": doc.get("email", ""),
            "user_name": doc.get("name", ""),
            "user_id": str(doc.get("_id") or ""),
        })

    # New mailboxes
    for doc in new_mailboxes:
        events.append({
            "type": "mailbox_added",
            "timestamp": doc.get("created_at"),
            "mailbox_name": doc.get("name", ""),
            "mailbox_email": doc.get("email", ""),
            "user_email": owner_email(doc),
            "user_id": str(doc.get("user_id") or ""),
        })

    # Mailbox sync activity
    for doc in syncs:
        events.append({
            "type": "sync_completed",
            "timestamp": doc.get("last_sync_at"),
            "mailbox_name": doc.get("name", ""),
            "mailbox_email": doc.get("email", ""),
            "sync_status": doc.get("sync_status", ""),
            "user_email": owner_email(doc),
            "user_id": str(doc.get("user_id") or ""),
        })

    # Feedback activity
    for doc in feedback:
        events.append({
            "type": "feedback_submitted",
            "timestamp": doc.get("created_at"),
            "user_id": str(doc.get("user_id") or ""),
            "user_email": owner_email(doc),
            "category": doc.get("category", "general"),
            "message_preview": _preview(doc.get("message")),
            "feedback_id": str(doc.get("_id") or ""),
        })

    # Sort newest activity first
    events.sort(
        key=_event_timestamp_key,
        reverse=True,
    )

    return events[:limit]


# --------------------------------------------------
# List All Mailboxes
# --------------------------------------------------

def list_all_mailboxes(
    q: str | None,
    sync_status: str | None,
    page: int,
    limit: int,
) -> dict:

    page, limit, skip = _page(page, limit)

    query = {}

    # Search by email or name
    if q and q.strip():
        query["$or"] = [
            {"email": _regex(q)},
            {"name": _regex(q)},
        ]

    # Filter by sync status
    if sync_status:
        query["sync_status"] = sync_status

    docs, total = dal.find_mailboxes_page(
        query, skip, limit
    )

    owners = dal.users_by_id([
        doc.get("user_id") for doc in docs if doc.get("user_id")
    ])

    rows = []

    for doc in docs:
        user_id = str(doc.get("user_id") or "")
        owner = owners.get(user_id, {})

        rows.append({
            **_mailbox_row(doc),
            "user_id": user_id,
            "user_email": owner.get("email", "unknown"),
            "user_name": owner.get("name", "unknown"),
        })

    return {
        "mailboxes": rows,
        "total": total,
        "page": page,
        "limit": limit,
    }


# --------------------------------------------------
# List Feedback
# --------------------------------------------------

def list_feedback(
    q: str | None,
    category: str | None,
    page: int,
    limit: int,
) -> dict:

    page, limit, skip = _page(page, limit)

    query = {}

    # Filter by category
    if category and category.strip().lower() != "all":
        query["category"] = category.strip().lower()

    # Search feedback messages
    if q and q.strip():
        query["message"] = _regex(q)

    docs, total = dal.find_feedback_page(
        query, skip, limit
    )

    owners = dal.users_by_id([
        doc.get("user_id") for doc in docs if doc.get("user_id")
    ])

    rows = []

    for doc in docs:
        user_id = str(doc.get("user_id") or "")
        owner = owners.get(user_id, {})

        rows.append({
            "id": str(doc.get("_id") or ""),
            "user_id": user_id,
            "user_email": owner.get("email", "—"),
            "user_name": owner.get("name", "—"),
            "category": doc.get("category", "general"),
            "message": doc.get("message", ""),
            "created_at": doc.get("created_at"),
        })

    return {
        "feedback": rows,
        "total": total,
        "page": page,
        "limit": limit,
    }


# --------------------------------------------------
# List Users
# --------------------------------------------------

def list_users(
    q: str | None,
    page: int,
    limit: int,
) -> dict:

    page, limit, skip = _page(page, limit)

    query = {}

    # Search by email or name
    if q and q.strip():
        query["$or"] = [
            {"email": _regex(q)},
            {"name": _regex(q)},
        ]

    docs, total = dal.find_users_page(
        query, skip, limit
    )

    rows = []

    for doc in docs:
        user_id = str(doc["_id"])

        mailbox_count, email_count = (
            dal.user_resource_counts(user_id)
        )

        rows.append({
            **_user_summary(doc),
            "mailbox_count": mailbox_count,
            "email_count": email_count,
        })

    return {
        "users": rows,
        "total": total,
        "page": page,
        "limit": limit,
    }


# --------------------------------------------------
# Get User Details
# --------------------------------------------------

def get_user_detail(user_id: str) -> dict | None:

    doc = dal.find_user_by_id(user_id)

    if not doc:
        return None

    detail = dal.fetch_user_detail_data(user_id)

    mailboxes = [
        _mailbox_row(mailbox)
        for mailbox in detail["mailboxes"]
    ]

    user = {
        **_user_summary(doc),
        "mailbox_count": detail["mailbox_count"],
        "email_count": detail["email_count"],
    }

    return {
        "user": user,
        "settings": detail["settings"],
        "mailboxes": mailboxes,
        "attachment_count": detail["attachment_count"],
        "has_agent_profile": detail["has_agent_profile"],
        "email_stats": detail["email_stats"],
    }


# --------------------------------------------------
# Update User
# --------------------------------------------------

def patch_user(
    user_id: str,
    changes: dict,
) -> dict | None:

    doc = dal.find_user_by_id(user_id)

    if not doc:
        return None

    if changes:
        dal.update_user_record(
            doc["_id"],
            user_id,
            changes,
        )

    updated_user = dal.find_user_by_id(user_id)
    if not updated_user:
        return None

    return _user_summary(updated_user)


# --------------------------------------------------
# Delete User
# --------------------------------------------------

def delete_user(user_id: str) -> bool:
    """Delete a user and all related MongoDB and Qdrant records."""

    doc = dal.find_user_by_id(user_id)

    if not doc:
        return False

    dal.delete_user_cascade(
        doc["_id"],
        user_id,
    )

    return True


def update_user_service(current_user_id: str, target_user_id: str, data: dict) -> dict:
    changes = {
        key: value
        for key, value in data.items()
        if key in ("disabled", "is_admin")
    }

    if not changes:
        raise build_error("Provide `disabled` and/or `is_admin`", ErrorCode.badRequest)

    if any(not isinstance(value, bool) for value in changes.values()):
        raise build_error("`disabled` and `is_admin` must be booleans", ErrorCode.badRequest)

    if target_user_id == current_user_id:
        if changes.get("disabled") or changes.get("is_admin") is False:
            raise build_error("You cannot disable or demote your own account.", ErrorCode.badRequest)

    user = patch_user(target_user_id, changes)
    if not user:
        raise build_error("User not found", ErrorCode.notFound)

    return {"user": user}


def delete_user_service(current_user_id: str, target_user_id: str) -> dict:
    if target_user_id == current_user_id:
        raise build_error("You cannot delete your own account from the admin panel.", ErrorCode.badRequest)

    deleted = delete_user(target_user_id)
    if not deleted:
        raise build_error("User not found", ErrorCode.notFound)

    return {"deleted": True}