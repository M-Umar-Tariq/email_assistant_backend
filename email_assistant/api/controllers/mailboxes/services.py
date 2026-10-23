from datetime import datetime, timezone

from bson import ObjectId
from bson.errors import InvalidId

from api.controllers.calendar.services import recompute_conflicts
from api.emails import bodies
from api.emails.queries import folder_query
from api.mail import google_oauth, imap
from api.utils.encryption import encrypt
from api.utils.vector_store import delete_chunks
from database.db import (
    deleted_messages_col,
    email_attachments_col,
    email_metadata_col,
    mailboxes_col,
    meetings_col,
)


class MailboxError(Exception):
    pass


def find_mailbox(user_id: str, mailbox_id: str) -> dict | None:
    try:
        return mailboxes_col().find_one({"_id": ObjectId(mailbox_id), "user_id": user_id})
    except (InvalidId, TypeError):
        return None


def default_mailbox(user_id: str) -> dict | None:
    return mailboxes_col().find_one({"user_id": user_id}, sort=[("created_at", 1)])


def list_mailboxes(user_id: str) -> list[dict]:
    return [_with_counts(doc) for doc in mailboxes_col().find({"user_id": user_id}).sort("created_at", -1)]


def get_mailbox(user_id: str, mailbox_id: str) -> dict | None:
    doc = find_mailbox(user_id, mailbox_id)
    return _with_counts(doc) if doc else None


def _ensure_unique(user_id: str, email: str) -> None:
    if mailboxes_col().find_one({"user_id": user_id, "email": email}):
        raise MailboxError("This mailbox is already connected.")


def create_mailbox(user_id: str, data: dict) -> dict:
    email = data["email"].strip().lower()
    _ensure_unique(user_id, email)
    imap.verify_credentials(data["imap_host"], data["imap_port"], data["imap_secure"], data["username"], data["password"])
    now = datetime.now(timezone.utc)
    doc = {
        "user_id": user_id,
        "name": data["name"].strip(),
        "email": email,
        "color": data["color"],
        "imap_host": data["imap_host"].strip(),
        "imap_port": data["imap_port"],
        "imap_secure": data["imap_secure"],
        "smtp_host": data["smtp_host"].strip(),
        "smtp_port": data["smtp_port"],
        "smtp_secure": data["smtp_secure"],
        "username": data["username"].strip(),
        "auth_type": "password",
        "encrypted_password": encrypt(data["password"]),
        "sync_status": "pending",
        "last_sync_at": None,
        "created_at": now,
        "updated_at": now,
    }
    doc["_id"] = mailboxes_col().insert_one(doc).inserted_id
    return _with_counts(doc)


def connect_google_mailbox(code: str, state: str) -> dict:
    """Finish the Google OAuth flow: create (or reconnect) a Gmail mailbox."""
    user_id = google_oauth.user_id_from_state(state)
    tokens = google_oauth.exchange_code(code)
    access_token = (tokens.get("access_token") or "").strip()
    refresh_token = (tokens.get("refresh_token") or "").strip()
    if not access_token or not refresh_token:
        raise MailboxError("Google did not return the required tokens.")
    profile = google_oauth.fetch_userinfo(access_token)
    email = (profile.get("email") or "").strip().lower()
    if not email:
        raise MailboxError("Google account email not found.")

    now = datetime.now(timezone.utc)
    fields = {
        "email": email,
        "imap_host": "imap.gmail.com",
        "imap_port": 993,
        "imap_secure": True,
        "smtp_host": "smtp.gmail.com",
        "smtp_port": 587,
        "smtp_secure": True,
        "username": email,
        "auth_type": "google_oauth",
        "provider": "gmail",
        "updated_at": now,
        **google_oauth.token_fields(access_token, tokens.get("expires_in"), refresh_token),
    }
    existing = mailboxes_col().find_one({"user_id": user_id, "email": email})
    if existing:
        mailboxes_col().update_one({"_id": existing["_id"]}, {"$set": fields})
        return _serialize({**existing, **fields})

    doc = {
        **fields,
        "user_id": user_id,
        "name": (profile.get("name") or "").strip() or email.split("@")[0],
        "color": "#0ea5e9",
        "encrypted_password": "",
        "sync_status": "pending",
        "last_sync_at": None,
        "created_at": now,
    }
    doc["_id"] = mailboxes_col().insert_one(doc).inserted_id
    return _serialize(doc)


def update_mailbox(user_id: str, mailbox_id: str, data: dict) -> dict | None:
    doc = find_mailbox(user_id, mailbox_id)
    if not doc:
        return None
    mailboxes_col().update_one({"_id": doc["_id"]}, {"$set": {**data, "updated_at": datetime.now(timezone.utc)}})
    return get_mailbox(user_id, mailbox_id)


def delete_mailbox(user_id: str, mailbox_id: str) -> bool:
    doc = find_mailbox(user_id, mailbox_id)
    if not doc:
        return False
    scope = {"user_id": user_id, "mailbox_id": mailbox_id}
    email_ids = email_metadata_col().distinct("_id", scope)
    meetings_col().delete_many({"user_id": user_id, "$or": [{"mailbox_id": mailbox_id}, {"email_id": {"$in": email_ids}}]})
    email_metadata_col().delete_many(scope)
    email_attachments_col().delete_many({"email_id": {"$in": email_ids}})
    bodies.delete_for_scope(user_id, mailbox_id)
    deleted_messages_col().delete_many(scope)
    delete_chunks(user_id, mailbox_id=mailbox_id)
    mailboxes_col().delete_one({"_id": doc["_id"]})
    recompute_conflicts(user_id)
    return True


def _with_counts(doc: dict) -> dict:
    user_id, mailbox_id = doc["user_id"], str(doc["_id"])
    inbox = folder_query(user_id, "inbox", mailbox_id)
    out = _serialize(doc)
    out["total_emails"] = email_metadata_col().count_documents(inbox)
    out["unread"] = email_metadata_col().count_documents({"$and": [inbox, {"read": False}]})
    return out


def _serialize(doc: dict) -> dict:
    return {
        "id": str(doc["_id"]),
        "name": doc.get("name", ""),
        "email": doc.get("email", ""),
        "color": doc.get("color", "#0ea5e9"),
        "provider": doc.get("provider", "imap"),
        "auth_type": doc.get("auth_type", "password"),
        "imap_host": doc.get("imap_host", ""),
        "imap_port": doc.get("imap_port", 993),
        "imap_secure": doc.get("imap_secure", True),
        "smtp_host": doc.get("smtp_host", ""),
        "smtp_port": doc.get("smtp_port", 587),
        "smtp_secure": doc.get("smtp_secure", True),
        "username": doc.get("username", ""),
        "last_sync_at": doc.get("last_sync_at"),
        "last_sync_error": doc.get("last_sync_error"),
        "sync_status": doc.get("sync_status", "pending"),
        "sync_total_fetched": int(doc.get("sync_total_fetched") or 0),
        "sync_processed": int(doc.get("sync_processed") or 0),
        "created_at": doc.get("created_at"),
    }
