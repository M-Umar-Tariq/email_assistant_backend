"""Conversation threading.

A conversation is stored as one email document (the first message we saw). Later
messages are embedded in it: replies from other people in `thread_replies`, replies
sent by the mailbox owner in `sent_replies`. `thread_message_ids` lists every embedded
Message-ID so later replies can find the conversation.
"""

from datetime import datetime, timezone

from api.emails import bodies
from api.emails.queries import INBOX, SENT
from database.db import email_metadata_col

THREAD_SUMMARY_FIELDS = {"ai_summary": "", "thread_summary_at": "", "thread_summary_reply_count": ""}


def message_id_variants(message_id: str) -> list[str]:
    """Older documents may store Message-IDs without angle brackets."""
    bare = (message_id or "").strip().strip("<>")
    return [f"<{bare}>", bare] if bare else []


def find_parent(user_id: str, mailbox_id: str, parsed: dict) -> dict | None:
    """Find the stored conversation a parsed message replies to."""
    candidates: list[str] = []
    for ref in [parsed.get("in_reply_to"), *reversed(parsed.get("references") or [])]:
        candidates += message_id_variants(ref)
    if not candidates:
        return None
    return email_metadata_col().find_one(
        {
            "user_id": user_id,
            "mailbox_id": mailbox_id,
            "state": {"$ne": SENT},
            "$or": [{"message_id": {"$in": candidates}}, {"thread_message_ids": {"$in": candidates}}],
        },
        sort=[("date", -1)],
    )


def _as_utc(value: datetime | None) -> datetime | None:
    if value is None:
        return None
    return value if value.tzinfo else value.replace(tzinfo=timezone.utc)


def attach_reply(parent: dict, parsed: dict, uid: int | None, owner_email: str) -> bool:
    """Embed `parsed` in the parent conversation. Returns False if it was already there."""
    message_id = parsed["message_id"]
    update: dict = {"$addToSet": {"thread_message_ids": message_id}}
    if uid is not None:
        update["$addToSet"]["thread_uids"] = uid

    known_ids = set(parent.get("thread_message_ids") or []) | {parent.get("message_id")}
    if set(message_id_variants(message_id)) & known_ids:
        email_metadata_col().update_one({"_id": parent["_id"]}, update)
        return False

    reply_date = _as_utc(parsed.get("date")) or datetime.now(timezone.utc)
    from_owner = parsed.get("from_email", "").lower() == (owner_email or "").lower()
    if from_owner:
        update["$push"] = {"sent_replies": {
            "message_id": message_id,
            "body": parsed.get("body_text", ""),
            "subject": parsed.get("subject", ""),
            "to": [address["email"] for address in parsed.get("to", [])],
            "cc": [address["email"] for address in parsed.get("cc", [])],
            "from_email": parsed.get("from_email", ""),
            "date": reply_date.isoformat(),
        }}
        update["$set"] = {"replied_at": parent.get("replied_at") or reply_date.isoformat()}
        update["$inc"] = {"reply_count": 1}
    else:
        update["$push"] = {"thread_replies": {
            "message_id": message_id,
            "from_name": parsed.get("from_name", ""),
            "from_email": parsed.get("from_email", ""),
            "to": parsed.get("to", []),
            "subject": parsed.get("subject", ""),
            "body": parsed.get("body_text", ""),
            "date": reply_date.isoformat(),
            "preview": parsed.get("preview", ""),
        }}
        # A new incoming reply re-surfaces the conversation as unread at the top of the inbox.
        update["$set"] = {"read": False, "state": INBOX, "snoozed_until": None}
        parent_date = _as_utc(parent.get("date"))
        if not parent_date or reply_date > parent_date:
            update["$set"]["date"] = reply_date
        if not parent.get("original_date") and parent_date:
            update["$set"]["original_date"] = parent_date

    update["$unset"] = THREAD_SUMMARY_FIELDS
    email_metadata_col().update_one({"_id": parent["_id"]}, update)
    bodies.save(parent["_id"], parent["user_id"], parent["mailbox_id"], message_id, parsed.get("body_html", ""))
    return True
