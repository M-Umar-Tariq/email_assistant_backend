"""Sending new emails, replies and forwards over SMTP."""

import base64
import uuid
from datetime import datetime, timezone

from api.controllers.mailboxes.services import find_mailbox
from api.controllers.settings.services import get_label_rules
from api.emails.queries import SENT
from api.emails.store import find_email
from api.mail import imap, smtp
from api.mail.threads import THREAD_SUMMARY_FIELDS
from api.utils.background import run_in_background
from api.utils.classify import assign_labels_batch
from database.db import email_attachments_col, email_metadata_col


class SendError(Exception):
    """Raised with a message meant for the user when an email cannot be sent."""


def _attachments_of(email_id: str) -> list[dict]:
    return list(email_attachments_col().find({"email_id": email_id}).sort("index", 1))


def _mailbox_for(user_id: str, mailbox_id: str | None, fallback_mailbox_id: str | None = None) -> dict:
    mailbox = find_mailbox(user_id, mailbox_id) if mailbox_id else None
    if not mailbox and fallback_mailbox_id:
        mailbox = find_mailbox(user_id, fallback_mailbox_id)
    if not mailbox:
        raise SendError("Mailbox not found")
    return mailbox


def _deliver(mailbox: dict, msg) -> None:
    try:
        smtp.send(mailbox, msg)
    except (imap.MailboxConnectionError, ValueError, RuntimeError) as exc:
        raise SendError(str(exc))
    run_in_background(imap.append_to_sent, mailbox, msg.as_bytes())


def _with_prefix(subject: str, prefix: str) -> str:
    subject = (subject or "").strip()
    if subject.lower().startswith(prefix.lower()):
        return subject
    return f"{prefix} {subject}".strip()


def _apply_labels_later(user_id: str, email_id: str, doc: dict) -> None:
    rules = get_label_rules(user_id)
    if not rules:
        return

    def label():
        labels = assign_labels_batch([doc], rules)[0]
        if labels:
            email_metadata_col().update_one({"_id": email_id}, {"$set": {"labels": labels}})
    run_in_background(label)


def _record_sent(user_id: str, mailbox: dict, msg, body: str, to: list[str], cc: list[str], attachments: list[dict]) -> dict:
    now = datetime.now(timezone.utc)
    doc = {
        "_id": str(uuid.uuid4()),
        "user_id": user_id,
        "mailbox_id": str(mailbox["_id"]),
        "imap_uid": None,
        "message_id": msg["Message-ID"],
        "thread_id": msg["Message-ID"],
        "subject": msg["Subject"],
        "from_name": mailbox.get("name", ""),
        "from_email": mailbox["email"],
        "to": [{"name": "", "email": address} for address in to],
        "cc": [{"name": "", "email": address} for address in cc],
        "date": now,
        "original_date": now,
        "preview": body[:300] or "(no preview)",
        "body_text": body,
        "has_attachment": bool(attachments),
        "attachments": attachments,
        "attachment_text": "",
        "read": True,
        "starred": False,
        "replied_at": None,
        "reply_count": 0,
        "labels": [],
        "priority": "medium",
        "snoozed_until": None,
        "state": SENT,
        "previous_state": SENT,
        "thread_replies": [],
        "sent_replies": [],
        "thread_message_ids": [],
        "thread_uids": [],
        "created_at": now,
    }
    email_metadata_col().insert_one(doc)
    _apply_labels_later(user_id, doc["_id"], doc)
    return doc


def send_email(user_id: str, data: dict) -> dict:
    mailbox = _mailbox_for(user_id, data["mailbox_id"])
    msg = smtp.build_message(mailbox, data["to"], data["subject"], data["body"], cc=data["cc"])
    _deliver(mailbox, msg)
    doc = _record_sent(user_id, mailbox, msg, data["body"], data["to"], data["cc"], [])
    return {"status": "sent", "id": doc["_id"], "to": data["to"], "subject": data["subject"]}


def _quote(original: dict) -> str:
    date = original.get("original_date") or original.get("date")
    when = date.strftime("%a, %b %d, %Y at %I:%M %p") if isinstance(date, datetime) else str(date or "")
    sender = f"{original.get('from_name', '')} <{original.get('from_email', '')}>".strip()
    quoted = "\n".join(f"> {line}" for line in (original.get("body_text") or "")[:4000].splitlines())
    return f"On {when}, {sender} wrote:\n{quoted}" if quoted else ""


def reply_email(user_id: str, email_id: str, data: dict) -> dict:
    original = find_email(user_id, email_id)
    if not original:
        raise SendError("Email not found")
    mailbox = _mailbox_for(user_id, data.get("mailbox_id"), original["mailbox_id"])
    to = data.get("to") or [original.get("from_email")]
    to = [address for address in to if address]
    if not to:
        raise SendError("Cannot determine the reply recipient; provide a 'to' address.")

    thread_ids = [original["message_id"], *(original.get("thread_message_ids") or [])]
    subject = _with_prefix(data.get("subject") or original.get("subject", ""), "Re:")
    quote = _quote(original)
    full_body = f"{data['body'].strip()}\n\n{quote}" if quote else data["body"].strip()
    msg = smtp.build_message(
        mailbox, to, subject, full_body, cc=data.get("cc"),
        in_reply_to=thread_ids[-1], references=[*(original.get("references") or []), *thread_ids[:-1]],
    )
    _deliver(mailbox, msg)

    sent_reply = {
        "message_id": msg["Message-ID"],
        "body": data["body"].strip(),
        "subject": subject,
        "to": to,
        "cc": data.get("cc") or [],
        "from_email": mailbox["email"],
        "date": datetime.now(timezone.utc).isoformat(),
    }
    email_metadata_col().update_one(
        {"_id": email_id},
        {
            "$set": {"replied_at": sent_reply["date"], "read": True},
            "$inc": {"reply_count": 1},
            "$push": {"sent_replies": sent_reply},
            "$addToSet": {"thread_message_ids": sent_reply["message_id"]},
            "$unset": THREAD_SUMMARY_FIELDS,
        },
    )
    run_in_background(imap.set_flag, _mailbox_for(user_id, original["mailbox_id"]),
                      [original["message_id"]], imap.ANSWERED, True)
    return {"status": "sent", "to": to, "subject": subject, "sent_reply": sent_reply}


def forward_email(user_id: str, email_id: str, data: dict) -> dict:
    original = find_email(user_id, email_id)
    if not original:
        raise SendError("Email not found")
    mailbox = _mailbox_for(user_id, data.get("mailbox_id"), original["mailbox_id"])
    subject = _with_prefix(data.get("subject") or original.get("subject", ""), "Fwd:")
    recipients = ", ".join(t.get("email", "") for t in original.get("to") or [] if isinstance(t, dict))
    header = "\n".join(filter(None, [
        "---------- Forwarded message ----------",
        f"From: {original.get('from_name', '')} <{original.get('from_email', '')}>",
        f"Date: {original.get('original_date') or original.get('date')}",
        f"Subject: {original.get('subject', '')}",
        f"To: {recipients}" if recipients else "",
    ]))
    intro = (data.get("body") or "").strip()
    body = f"{intro}\n\n{header}\n\n{original.get('body_text') or ''}" if intro else f"{header}\n\n{original.get('body_text') or ''}"

    msg = smtp.build_message(mailbox, data["to"], subject, body, cc=data.get("cc"))
    stored_attachments = _attachments_of(email_id)
    attachments = []
    for attachment in stored_attachments:
        maintype, _, subtype = (attachment.get("content_type") or "application/octet-stream").partition("/")
        msg.add_attachment(base64.b64decode(attachment["data_b64"]), maintype=maintype,
                           subtype=subtype or "octet-stream", filename=attachment["filename"])
        attachments.append({key: attachment[key] for key in ("filename", "content_type", "size")} | {"has_text": False})
    _deliver(mailbox, msg)
    doc = _record_sent(user_id, mailbox, msg, body, data["to"], data.get("cc") or [], attachments)
    for index, attachment in enumerate(stored_attachments):
        email_attachments_col().insert_one({
            **{key: attachment[key] for key in ("filename", "content_type", "size", "data_b64")},
            "email_id": doc["_id"], "user_id": user_id, "mailbox_id": doc["mailbox_id"], "index": index,
        })
    return {"status": "sent", "id": doc["_id"], "to": data["to"], "cc": data.get("cc") or [], "subject": subject}
