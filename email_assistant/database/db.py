"""
MongoDB and Qdrant clients plus collection accessors.

MongoDB is the single source of truth for users, mailboxes and email content.
Qdrant only stores embedding vectors used for semantic search.
"""

import logging
from datetime import datetime, timedelta, timezone
from functools import lru_cache

from django.conf import settings
from pymongo import ASCENDING, DESCENDING, MongoClient
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams

logger = logging.getLogger(__name__)

EMBEDDING_VECTOR_SIZE = 1536


# ── MongoDB ──────────────────────────────────────────────────────────────────

@lru_cache(maxsize=1)
def _mongo_client() -> MongoClient:
    return MongoClient(settings.MONGODB_URI, tz_aware=True)


def get_db():
    return _mongo_client()[settings.MONGODB_DB_NAME]


def users_col():
    return get_db()["users"]


def user_settings_col():
    return get_db()["user_settings"]


def refresh_tokens_col():
    return get_db()["refresh_tokens"]


def password_reset_codes_col():
    return get_db()["password_reset_codes"]


def mailboxes_col():
    return get_db()["mailboxes"]


def email_metadata_col():
    """One document per email: content, flags, labels and embedded thread replies."""
    return get_db()["email_metadata"]


def email_bodies_col():
    """HTML bodies, one document per message (see api.controllers.mail.bodies)."""
    return get_db()["email_bodies"]


def email_attachments_col():
    """Attachment binaries (base64), keyed by (email_id, index)."""
    return get_db()["email_attachments"]


def deleted_messages_col():
    """Messages the user permanently deleted, so sync never re-imports them."""
    return get_db()["deleted_messages"]


def agent_profiles_col():
    return get_db()["agent_profiles"]


def meetings_col():
    return get_db()["meetings"]


def feedback_col():
    return get_db()["feedback"]


# ── Qdrant ───────────────────────────────────────────────────────────────────

@lru_cache(maxsize=1)
def get_qdrant() -> QdrantClient:
    kwargs = {
        "url": settings.QDRANT_URL,
        "check_compatibility": False,
        "timeout": settings.QDRANT_TIMEOUT,
    }
    if settings.QDRANT_API_KEY:
        kwargs["api_key"] = settings.QDRANT_API_KEY
    return QdrantClient(**kwargs)


def ensure_qdrant_collection() -> None:
    """Create the chunk collection and its payload indexes if missing."""
    client = get_qdrant()
    name = settings.QDRANT_COLLECTION_EMAIL_CHUNKS
    existing = {c.name for c in client.get_collections().collections}
    if name not in existing:
        client.create_collection(
            collection_name=name,
            vectors_config=VectorParams(size=EMBEDDING_VECTOR_SIZE, distance=Distance.COSINE),
        )
    for field in ("email_id", "user_id", "mailbox_id"):
        try:
            client.create_payload_index(collection_name=name, field_name=field, field_schema="keyword")
        except Exception:
            pass  # index already exists


# ── Startup maintenance ──────────────────────────────────────────────────────

# The only unique constraints the data model needs, per collection (key sets, order-insensitive).
_ALLOWED_UNIQUE_KEYS = {
    "users": [{"email"}],
    "user_settings": [{"user_id"}],
    "agent_profiles": [{"user_id"}],
    "mailboxes": [],
    "refresh_tokens": [],
    "email_metadata": [{"user_id", "mailbox_id", "message_id"}],
    "email_attachments": [{"user_id", "email_id", "index"}, {"email_id", "index"}],
    "email_bodies": [{"email_id", "message_id"}],
    "deleted_messages": [],
    "meetings": [],
    "feedback": [],
    "password_reset_codes": [{"email"}],
}


def _drop_legacy_unique_indexes() -> None:
    """Older versions left unique indexes that break inserts today (djongo's null `id`
    index, and one allowing a single attachment per email). Drop any unexpected ones."""
    for name, allowed in _ALLOWED_UNIQUE_KEYS.items():
        col = get_db()[name]
        for index in col.list_indexes():
            if index.get("unique") and index["name"] != "_id_" and set(index["key"].keys()) not in allowed:
                col.drop_index(index["name"])
                logger.warning("Dropped legacy unique index %s on %s", index["name"], name)


def _dedupe_emails() -> None:
    """Keep one document per (user, mailbox, message_id) so the unique index can be built."""
    col = email_metadata_col()
    duplicates = col.aggregate([
        {"$group": {
            "_id": {"user_id": "$user_id", "mailbox_id": "$mailbox_id", "message_id": "$message_id"},
            "ids": {"$push": "$_id"},
            "count": {"$sum": 1},
        }},
        {"$match": {"count": {"$gt": 1}}},
    ], allowDiskUse=True)
    for group in duplicates:
        col.delete_many({"_id": {"$in": group["ids"][1:]}})


def _create_index(collection, keys, **kwargs) -> None:
    try:
        collection.create_index(keys, **kwargs)
    except Exception as exc:
        logger.warning("Index %s on %s not created: %s", keys, collection.name, exc)


def ensure_indexes() -> None:
    _drop_legacy_unique_indexes()
    _dedupe_emails()
    _create_index(users_col(), "email", unique=True)
    _create_index(user_settings_col(), "user_id", unique=True)
    _create_index(refresh_tokens_col(), "token")
    _create_index(refresh_tokens_col(), "expires_at", expireAfterSeconds=0)
    _create_index(password_reset_codes_col(), "email", unique=True)
    _create_index(password_reset_codes_col(), "expires_at", expireAfterSeconds=0)
    _create_index(mailboxes_col(), [("user_id", ASCENDING)])
    emails = email_metadata_col()
    # Folder listings: equality on user/mailbox/state, then the sort key — served from the index.
    _create_index(emails, [("user_id", ASCENDING), ("mailbox_id", ASCENDING), ("state", ASCENDING), ("date", DESCENDING)])
    _create_index(emails, [("user_id", ASCENDING), ("state", ASCENDING), ("date", DESCENDING)])
    # Unread filters and badge counts are the most frequent narrowing on top of a folder.
    _create_index(emails, [("user_id", ASCENDING), ("mailbox_id", ASCENDING), ("state", ASCENDING),
                           ("read", ASCENDING), ("date", DESCENDING)])
    _create_index(emails, [("user_id", ASCENDING), ("mailbox_id", ASCENDING), ("message_id", ASCENDING)], unique=True)
    _create_index(emails, [("user_id", ASCENDING), ("mailbox_id", ASCENDING), ("thread_message_ids", ASCENDING)])
    _create_index(emails, [("user_id", ASCENDING), ("mailbox_id", ASCENDING), ("imap_uid", ASCENDING)])
    # Counting today's arrivals, and the star folder.
    _create_index(emails, [("user_id", ASCENDING), ("state", ASCENDING), ("original_date", DESCENDING)])
    _create_index(emails, [("user_id", ASCENDING), ("starred", ASCENDING), ("date", DESCENDING)])
    _create_index(email_attachments_col(), [("email_id", ASCENDING), ("index", ASCENDING)])
    _create_index(email_attachments_col(), [("user_id", ASCENDING), ("mailbox_id", ASCENDING)])
    _create_index(email_bodies_col(), [("email_id", ASCENDING), ("message_id", ASCENDING)], unique=True)
    _create_index(email_bodies_col(), [("user_id", ASCENDING), ("mailbox_id", ASCENDING)])
    _create_index(deleted_messages_col(), [("user_id", ASCENDING), ("mailbox_id", ASCENDING), ("message_id", ASCENDING)])
    _create_index(agent_profiles_col(), "user_id", unique=True)
    _create_index(meetings_col(), [("user_id", ASCENDING), ("start", ASCENDING)])
    _create_index(feedback_col(), [("user_id", ASCENDING), ("created_at", DESCENDING)])


def reset_stale_syncs(max_age_minutes: int = 15) -> None:
    """A crash or restart can leave a mailbox stuck in 'syncing'."""
    cutoff = datetime.now(timezone.utc) - timedelta(minutes=max_age_minutes)
    mailboxes_col().update_many(
        {"sync_status": "syncing", "$or": [{"sync_started_at": None}, {"sync_started_at": {"$lte": cutoff}}]},
        {"$set": {"sync_status": "cancelled", "sync_started_at": None}},
    )


def _backfill_meeting_mailboxes() -> None:
    """Older email-derived meetings were saved without mailbox_id."""
    meetings = meetings_col()
    for meeting in meetings.find({"mailbox_id": None, "email_id": {"$nin": [None, ""]}}, {"email_id": 1}):
        email = email_metadata_col().find_one({"_id": meeting["email_id"]}, {"mailbox_id": 1})
        if email:
            meetings.update_one({"_id": meeting["_id"]}, {"$set": {"mailbox_id": email["mailbox_id"]}})


def _backfill_original_dates() -> None:
    """`original_date` is when a conversation arrived; `date` moves when replies arrive."""
    email_metadata_col().update_many({"original_date": None}, [{"$set": {"original_date": "$date"}}])


def _backfill_email_state() -> None:
    """Replace the old archived/trashed/spam/is_sent booleans with a single `state`."""
    emails = email_metadata_col()
    if not emails.count_documents({"state": None}, limit=1):
        return
    from api.controllers.mail.queries import ARCHIVED, INBOX, SENT, SPAM, TRASHED

    # Most specific first: the old code set `trashed` alongside `spam`.
    for state, condition in (
        (SPAM, {"spam": True}),
        (TRASHED, {"trashed": True}),
        (SENT, {"is_sent": True}),
        (ARCHIVED, {"archived": True}),
        (INBOX, {}),
    ):
        result = emails.update_many({"state": None, **condition}, {"$set": {"state": state}})
        if result.modified_count:
            logger.info("Backfilled state=%s on %d emails", state, result.modified_count)
    emails.update_many({}, {"$unset": {"archived": "", "trashed": "", "spam": "", "is_sent": ""}})


def run_startup_tasks() -> None:
    """Idempotent maintenance executed once when a server process starts."""
    for task in (_backfill_email_state, ensure_indexes, reset_stale_syncs, _backfill_meeting_mailboxes,
                 _backfill_original_dates, ensure_qdrant_collection):
        try:
            task()
        except Exception as exc:
            logger.error("Startup task %s failed: %s", task.__name__, exc)
