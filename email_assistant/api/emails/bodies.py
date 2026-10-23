"""Storage for email HTML bodies.

HTML bodies are by far the largest part of an email (often tens of kilobytes, since
inline images are embedded) but are only needed when someone opens the email. Keeping
them out of `email_metadata` keeps that collection small enough for folder listings
and counts to be served from an index.

One document per message, so a conversation's replies are stored alongside its root.
"""

from pymongo import UpdateOne

from database.db import email_bodies_col


def save(email_id: str, user_id: str, mailbox_id: str, message_id: str, html: str) -> None:
    if not html:
        return
    email_bodies_col().update_one(
        {"email_id": email_id, "message_id": message_id},
        {"$set": {"user_id": user_id, "mailbox_id": mailbox_id, "html": html}},
        upsert=True,
    )


def save_many(rows: list[dict]) -> None:
    """`rows`: {email_id, user_id, mailbox_id, message_id, html} — empty html is skipped."""
    operations = [
        UpdateOne(
            {"email_id": row["email_id"], "message_id": row["message_id"]},
            {"$set": {"user_id": row["user_id"], "mailbox_id": row["mailbox_id"], "html": row["html"]}},
            upsert=True,
        )
        for row in rows if row.get("html")
    ]
    if operations:
        email_bodies_col().bulk_write(operations, ordered=False)


def html_by_message(email_id: str) -> dict[str, str]:
    """Every stored HTML body of a conversation, keyed by Message-ID."""
    return {
        doc["message_id"]: doc.get("html") or ""
        for doc in email_bodies_col().find({"email_id": email_id}, {"message_id": 1, "html": 1})
    }


def delete_for_emails(email_ids: list[str]) -> None:
    if email_ids:
        email_bodies_col().delete_many({"email_id": {"$in": email_ids}})


def delete_for_scope(user_id: str, mailbox_id: str | None = None) -> None:
    query = {"user_id": user_id}
    if mailbox_id:
        query["mailbox_id"] = mailbox_id
    email_bodies_col().delete_many(query)
