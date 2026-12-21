from datetime import datetime, timedelta, timezone
from bson import ObjectId
from bson.errors import InvalidId
from api.controllers.authentication.jwt import find_user
from api.controllers.assistant.vector_store import delete_chunks
from database.db import (
    agent_profiles_col,
    deleted_messages_col,
    email_attachments_col,
    email_bodies_col,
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


# --------------------------------------------------
# User Lookup
# --------------------------------------------------

def find_user_by_id(user_id: str) -> dict | None:
    return find_user(user_id)


def users_by_id(user_ids) -> dict[str, dict]:
    object_ids = []

    for user_id in set(user_ids):
        if not user_id:
            continue
        try:
            object_ids.append(ObjectId(user_id))
        except (InvalidId, TypeError):
            continue

    users = users_col().find({
        "_id": {"$in": object_ids}
    })

    return {
        str(user["_id"]): user
        for user in users
    }


# --------------------------------------------------
# Mailbox Email Counts
# --------------------------------------------------

def mailbox_email_counts(
    user_id: str | None,
    mailbox_id: str,
) -> tuple[int, int]:

    emails = email_metadata_col()

    query = {
        "mailbox_id": mailbox_id,
    }
    if user_id:
        query["user_id"] = user_id

    total_emails = emails.count_documents(query)

    unread_emails = emails.count_documents({
        **query,
        "read": False,
    })

    return total_emails, unread_emails


# --------------------------------------------------
# Daily Statistics
# --------------------------------------------------

def daily_counts(
    collection,
    field: str,
    days: int,
) -> list[dict]:

    today = datetime.now(timezone.utc).replace(
        hour=0,
        minute=0,
        second=0,
        microsecond=0,
    )

    rows = []

    for offset in range(days - 1, -1, -1):
        day = today - timedelta(days=offset)
        next_day = day + timedelta(days=1)

        count = collection.count_documents({
            field: {
                "$gte": day,
                "$lt": next_day,
            }
        })

        rows.append({
            "date": day.strftime("%Y-%m-%d"),
            "count": count,
        })

    return rows


# --------------------------------------------------
# Database Health Checks
# --------------------------------------------------

def mongodb_ok() -> bool:
    try:
        get_db().command("ping")
        return True

    except Exception:
        return False


def qdrant_ok() -> bool:
    try:
        get_qdrant().get_collections()
        return True

    except Exception:
        return False


# --------------------------------------------------
# Dashboard Statistics
# --------------------------------------------------

def fetch_stats_data(
    now: datetime,
    dashboard_days: int,
    top_rows: int,
    sync_statuses: tuple[str, ...],
) -> dict:

    users = users_col()
    mailboxes = mailboxes_col()
    emails = email_metadata_col()

    # Total records
    total_users = users.count_documents({})
    total_mailboxes = mailboxes.count_documents({})
    total_emails = emails.count_documents({})

    # Top users by email count
    top_user_rows = list(emails.aggregate([
        {
            "$group": {
                "_id": "$user_id",
                "count": {"$sum": 1},
            }
        },
        {
            "$sort": {"count": -1}
        },
        {
            "$limit": top_rows
        },
    ]))

    # Top mailboxes by email count
    top_mailbox_rows = list(emails.aggregate([
        {
            "$group": {
                "_id": "$mailbox_id",
                "count": {"$sum": 1},
            }
        },
        {
            "$sort": {"count": -1}
        },
        {
            "$limit": top_rows
        },
    ]))

    # Get mailbox details
    mailbox_docs = {}

    for row in top_mailbox_rows:
        mailbox_id = row["_id"]

        try:
            mailbox = mailboxes.find_one({
                "_id": ObjectId(mailbox_id)
            })

        except (InvalidId, TypeError):
            mailbox = None

        mailbox_docs[mailbox_id] = mailbox or {}

    # Get owners of top users and mailboxes
    user_ids = [
        row["_id"]
        for row in top_user_rows
        if row.get("_id")
    ]

    mailbox_owner_ids = [
        doc.get("user_id")
        for doc in mailbox_docs.values()
        if doc.get("user_id")
    ]

    owners = users_by_id(
        user_ids + mailbox_owner_ids
    )

    # Feedback statistics
    feedback = feedback_col()

    categories = ("general", "idea", "bug")

    by_category = {
        category: feedback.count_documents({
            "category": category
        })
        for category in categories
    }

    by_category["other"] = feedback.count_documents({
        "category": {
            "$nin": ["general", "idea", "bug"]
        }
    })

    # Return all dashboard data
    return {
        "total_users": total_users,
        "total_mailboxes": total_mailboxes,
        "total_emails": total_emails,

        "attachments": email_attachments_col().count_documents({}),
        "agent_profiles": agent_profiles_col().count_documents({}),
        "meetings": meetings_col().count_documents({}),
        "feedback_submissions": feedback.count_documents({}),

        "active_sessions": refresh_tokens_col().count_documents({
            "expires_at": {"$gte": now}
        }),

        "signups_today": users.count_documents({
            "created_at": {
                "$gte": now.replace(
                    hour=0,
                    minute=0,
                    second=0,
                    microsecond=0,
                )
            }
        }),

        "signups_week": users.count_documents({
            "created_at": {
                "$gte": now - timedelta(days=dashboard_days)
            }
        }),

        "sync_statuses": {
            sync_status: mailboxes.count_documents({
                "sync_status": sync_status
            })
            for sync_status in sync_statuses
        },

        "daily_signups": daily_counts(
            users, "created_at", dashboard_days
        ),

        "daily_email_volume": daily_counts(
            emails, "original_date", dashboard_days
        ),

        "top_user_rows": top_user_rows,
        "top_mailbox_rows": top_mailbox_rows,
        "mailbox_docs": mailbox_docs,
        "owners": owners,

        "engagement": {
            "read": emails.count_documents({"read": True}),
            "unread": emails.count_documents({"read": False}),
            "starred": emails.count_documents({"starred": True}),
        },

        "users_disabled": users.count_documents({
            "disabled": True
        }),

        "users_admin_flag": users.count_documents({
            "is_admin": True
        }),

        "feedback_by_category": by_category,

        "meetings_conflicting": meetings_col().count_documents({
            "conflict": True
        }),
    }


# --------------------------------------------------
# Recent Activity
# --------------------------------------------------

def fetch_recent_activity_records(
    limit: int,
) -> tuple[
    list[dict],
    list[dict],
    list[dict],
    list[dict],
    dict[str, dict],
]:

    # Latest user registrations
    registrations = list(
        users_col()
        .find()
        .sort("created_at", -1)
        .limit(limit)
    )

    # Recently added mailboxes
    new_mailboxes = list(
        mailboxes_col()
        .find()
        .sort("created_at", -1)
        .limit(limit)
    )

    # Latest mailbox syncs
    syncs = list(
        mailboxes_col()
        .find({"last_sync_at": {"$ne": None}})
        .sort("last_sync_at", -1)
        .limit(limit)
    )

    # Latest feedback submissions
    feedback = list(
        feedback_col()
        .find()
        .sort("created_at", -1)
        .limit(limit)
    )

    # Find owners for activity records
    activity_records = new_mailboxes + syncs + feedback

    user_ids = [
        doc.get("user_id")
        for doc in activity_records
        if doc.get("user_id")
    ]

    owners = users_by_id(user_ids)

    return (
        registrations,
        new_mailboxes,
        syncs,
        feedback,
        owners,
    )


# --------------------------------------------------
# Paginated Mailboxes
# --------------------------------------------------

def find_mailboxes_page(
    query: dict,
    skip: int,
    limit: int,
) -> tuple[list[dict], int]:

    mailboxes = mailboxes_col()

    docs = list(
        mailboxes.find(query)
        .sort("created_at", -1)
        .skip(skip)
        .limit(limit)
    )

    total = mailboxes.count_documents(query)

    return docs, total


# --------------------------------------------------
# Paginated Feedback
# --------------------------------------------------

def find_feedback_page(
    query: dict,
    skip: int,
    limit: int,
) -> tuple[list[dict], int]:

    feedback = feedback_col()

    docs = list(
        feedback.find(query)
        .sort("created_at", -1)
        .skip(skip)
        .limit(limit)
    )

    total = feedback.count_documents(query)

    return docs, total


# --------------------------------------------------
# Paginated Users
# --------------------------------------------------

def find_users_page(
    query: dict,
    skip: int,
    limit: int,
) -> tuple[list[dict], int]:

    users = users_col()

    docs = list(
        users.find(query)
        .sort("created_at", -1)
        .skip(skip)
        .limit(limit)
    )

    total = users.count_documents(query)

    return docs, total


# --------------------------------------------------
# User Resource Counts
# --------------------------------------------------

def user_resource_counts(
    user_id: str,
) -> tuple[int, int]:

    mailbox_count = mailboxes_col().count_documents({
        "user_id": user_id
    })

    email_count = email_metadata_col().count_documents({
        "user_id": user_id
    })

    return mailbox_count, email_count


# --------------------------------------------------
# User Details
# --------------------------------------------------

def fetch_user_detail_data(user_id: str) -> dict:

    # User settings
    settings = user_settings_col().find_one(
        {"user_id": user_id},
        {"_id": 0},
    )

    emails = email_metadata_col()

    # User mailboxes
    mailboxes = list(
        mailboxes_col()
        .find({"user_id": user_id})
        .sort("created_at", -1)
    )

    # Resource counts
    mailbox_count = mailboxes_col().count_documents({
        "user_id": user_id
    })

    email_count = emails.count_documents({
        "user_id": user_id
    })

    attachment_count = email_attachments_col().count_documents({
        "user_id": user_id
    })

    # Check whether agent profile exists
    has_agent_profile = (
        agent_profiles_col().count_documents(
            {"user_id": user_id},
            limit=1,
        ) > 0
    )

    # Email statistics
    email_stats = {
        "total_read": emails.count_documents({
            "user_id": user_id,
            "read": True,
        }),

        "total_unread": emails.count_documents({
            "user_id": user_id,
            "read": False,
        }),

        "total_starred": emails.count_documents({
            "user_id": user_id,
            "starred": True,
        }),
    }

    return {
        "mailbox_count": mailbox_count,
        "email_count": email_count,
        "settings": settings,
        "mailboxes": mailboxes,
        "attachment_count": attachment_count,
        "has_agent_profile": has_agent_profile,
        "email_stats": email_stats,
    }


# --------------------------------------------------
# Update User
# --------------------------------------------------

def update_user_record(
    user_oid,
    user_id: str,
    changes: dict,
) -> None:

    # Update user fields
    users_col().update_one(
        {"_id": user_oid},
        {
            "$set": {
                **changes,
                "updated_at": datetime.now(timezone.utc),
            }
        },
    )

    # Remove refresh tokens if account is disabled
    if changes.get("disabled"):
        refresh_tokens_col().delete_many({
            "user_id": user_id
        })


# --------------------------------------------------
# Delete User and Related Data
# --------------------------------------------------

def delete_user_cascade(
    user_oid,
    user_id: str,
) -> None:

    # Collections containing user records
    collections = (
        email_metadata_col,
        email_attachments_col,
        email_bodies_col,
        deleted_messages_col,
        mailboxes_col,
        user_settings_col,
        agent_profiles_col,
        refresh_tokens_col,
        meetings_col,
        feedback_col,
    )

    # Delete user records from MongoDB
    for collection in collections:
        collection().delete_many({
            "user_id": user_id
        })

    # Delete user embeddings from Qdrant
    delete_chunks(user_id)

    # Delete the user account
    users_col().delete_one({
        "_id": user_oid
    })
