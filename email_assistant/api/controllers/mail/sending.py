
"""Services for sending, replying to, and forwarding emails."""

import base64
import uuid
from datetime import datetime, timezone

from api.controllers.mailboxes.services import find_mailbox
from api.controllers.mail import dal
from api.controllers.settings.services import get_label_rules

from api.controllers.mail.background import run_in_background
from api.controllers.mail.queries import SENT
from api.controllers.assistant.classify import assign_labels_batch
from api.controllers.mailboxes import imap, smtp


# --------------------------------------------------
# Custom Exception
# --------------------------------------------------

class SendError(Exception):
    """Raised when an email cannot be sent."""


# --------------------------------------------------
# Find Mailbox for Sending
# --------------------------------------------------

def _mailbox_for(
    user_id: str,
    mailbox_id: str | None,
    fallback_mailbox_id: str | None = None,
) -> dict:

    # Find the requested mailbox
    mailbox = (
        find_mailbox(user_id, mailbox_id)
        if mailbox_id
        else None
    )

    # Try the fallback mailbox if needed
    if not mailbox and fallback_mailbox_id:
        mailbox = find_mailbox(
            user_id,
            fallback_mailbox_id,
        )

    # Stop if no mailbox is available
    if not mailbox:
        raise SendError("Mailbox not found")

    return mailbox


# --------------------------------------------------
# Deliver Email
# --------------------------------------------------

def _deliver(mailbox: dict, msg) -> None:

    # Send message through SMTP
    try:
        smtp.send(mailbox, msg)

    except (
        imap.MailboxConnectionError,
        ValueError,
        RuntimeError,
    ) as exc:
        raise SendError(str(exc))

    # Save a copy in the Sent folder asynchronously
    run_in_background(
        imap.append_to_sent,
        mailbox,
        msg.as_bytes(),
    )


# --------------------------------------------------
# Add Prefix to Email Subject
# --------------------------------------------------

def _with_prefix(
    subject: str,
    prefix: str,
) -> str:

    # Clean the subject
    subject = (subject or "").strip()

    # Avoid adding an existing prefix again
    if subject.lower().startswith(prefix.lower()):
        return subject

    # Add the prefix
    return f"{prefix} {subject}".strip()


# --------------------------------------------------
# Apply Email Labels in Background
# --------------------------------------------------

def _apply_labels_later(
    user_id: str,
    email_id: str,
    doc: dict,
) -> None:

    # Get user's automatic labeling rules
    rules = get_label_rules(user_id)

    if not rules:
        return

    # Background labeling task
    def label():

        # Classify the email
        labels = assign_labels_batch(
            [doc],
            rules,
        )[0]

        # Save labels if any were assigned
        if labels:
            dal.update_email_labels(
                email_id,
                labels,
            )

    # Start background task
    run_in_background(label)


# --------------------------------------------------
# Save Sent Email to Database
# --------------------------------------------------

def _record_sent(
    user_id: str,
    mailbox: dict,
    msg,
    body: str,
    to: list[str],
    cc: list[str],
    attachments: list[dict],
) -> dict:

    # Get current UTC time
    now = datetime.now(timezone.utc)

    # Format recipients
    to_recipients = [
        {"name": "", "email": address}
        for address in to
    ]

    cc_recipients = [
        {"name": "", "email": address}
        for address in cc
    ]

    # Check if body contains HTML tags
    import re
    is_html = bool(
        re.search(r"<(br|p|div|b|i|u|h[1-6]|table|a|html)\b", body or "", re.IGNORECASE)
    )

    if is_html:
        from api.controllers.mailboxes.smtp import html_to_plain_text
        plain_body = html_to_plain_text(body)
        preview_text = plain_body[:300]
    else:
        plain_body = body
        preview_text = body[:300]

    # Prepare sent email document
    doc = {
        # Email identity
        "_id": str(uuid.uuid4()),
        "user_id": user_id,
        "mailbox_id": str(mailbox["_id"]),
        "imap_uid": None,
        "message_id": msg["Message-ID"],
        "thread_id": msg["Message-ID"],

        # Email information
        "subject": msg["Subject"],
        "from_name": mailbox.get("name", ""),
        "from_email": mailbox["email"],
        "to": to_recipients,
        "cc": cc_recipients,

        # Date information
        "date": now,
        "original_date": now,

        # Email content
        "preview": preview_text or "(no preview)",
        "body_text": plain_body,

        # Attachments
        "has_attachment": bool(attachments),
        "attachments": attachments,
        "attachment_text": "",

        # Email status
        "read": True,
        "starred": False,
        "replied_at": None,
        "reply_count": 0,
        "labels": [],
        "priority": "medium",
        "snoozed_until": None,

        # Folder state
        "state": SENT,
        "previous_state": SENT,

        # Thread information
        "thread_replies": [],
        "sent_replies": [],
        "thread_message_ids": [],
        "thread_uids": [],

        # Timestamp
        "created_at": now,
    }

    # Save email in database
    dal.insert_sent_email(doc)

    if is_html:
        from api.controllers.mail import bodies
        bodies.save(
            email_id=doc["_id"],
            user_id=user_id,
            mailbox_id=doc["mailbox_id"],
            message_id=doc["message_id"],
            html=body,
        )

    # Schedule automatic labeling
    _apply_labels_later(
        user_id,
        doc["_id"],
        doc,
    )

    return doc


# ==================================================
# SEND NEW EMAIL
# ==================================================

def send_email(
    user_id: str,
    data: dict,
) -> dict:

    # Step 1: Find sending mailbox
    mailbox = _mailbox_for(
        user_id,
        data["mailbox_id"],
    )

    # Step 2: Build email message
    msg = smtp.build_message(
        mailbox,
        data["to"],
        data["subject"],
        data["body"],
        cc=data["cc"],
    )

    # Step 3: Send email
    _deliver(mailbox, msg)

    # Step 4: Save sent email
    doc = _record_sent(
        user_id,
        mailbox,
        msg,
        data["body"],
        data["to"],
        data["cc"],
        [],
    )

    # Step 5: Return sending result
    return {
        "status": "sent",
        "id": doc["_id"],
        "to": data["to"],
        "subject": data["subject"],
    }


# ==================================================
# REPLY TO EMAIL
# ==================================================


# --------------------------------------------------
# Format Original Email as a Quote
# --------------------------------------------------

def _quote(original: dict) -> str:

    # Get original email date
    date = (
        original.get("original_date")
        or original.get("date")
    )

    # Format date for the reply
    if isinstance(date, datetime):
        when = date.strftime(
            "%a, %b %d, %Y at %I:%M %p"
        )
    else:
        when = str(date or "")

    # Format original sender
    sender = (
        f"{original.get('from_name', '')} "
        f"<{original.get('from_email', '')}>"
    ).strip()

    # Get first 4000 characters of original body
    original_body = (
        original.get("body_text") or ""
    )[:4000]

    # Add quote marker to each line
    quoted = "\n".join(
        f"> {line}"
        for line in original_body.splitlines()
    )

    # Return formatted quote
    if quoted:
        return f"On {when}, {sender} wrote:\n{quoted}"

    return ""


# --------------------------------------------------
# Reply to Existing Email
# --------------------------------------------------

def reply_email(
    user_id: str,
    email_id: str,
    data: dict,
) -> dict:

    # Step 1: Find original email
    original = dal.find_email_doc(
        user_id,
        email_id,
    )

    if not original:
        raise SendError("Email not found")

    # Step 2: Find sending mailbox
    mailbox = _mailbox_for(
        user_id,
        data.get("mailbox_id"),
        original["mailbox_id"],
    )

    # Step 3: Determine reply recipients
    to = (
        data.get("to")
        or [original.get("from_email")]
    )

    # Remove empty recipient addresses
    to = [
        address
        for address in to
        if address
    ]

    if not to:
        raise SendError(
            "Cannot determine the reply recipient; provide a 'to' address."
        )

    # Step 4: Get message IDs for email threading
    thread_ids = [
        original["message_id"],
        *(original.get("thread_message_ids") or []),
    ]

    # Step 5: Prepare reply subject
    subject = _with_prefix(
        data.get("subject") or original.get("subject", ""),
        "Re:",
    )

    # Step 6: Prepare quoted original email
    quote = _quote(original)

    reply_body = data["body"].strip()

    if quote:
        full_body = f"{reply_body}\n\n{quote}"
    else:
        full_body = reply_body

    # Step 7: Build reply message
    msg = smtp.build_message(
        mailbox,
        to,
        subject,
        full_body,
        cc=data.get("cc"),
        in_reply_to=thread_ids[-1],
        references=[
            *(original.get("references") or []),
            *thread_ids[:-1],
        ],
    )

    # Step 8: Send reply
    _deliver(mailbox, msg)

    # Step 9: Prepare sent reply record
    sent_reply = {
        "message_id": msg["Message-ID"],
        "body": data["body"].strip(),
        "subject": subject,
        "to": to,
        "cc": data.get("cc") or [],
        "from_email": mailbox["email"],
        "date": datetime.now(timezone.utc).isoformat(),
    }

    # Step 10: Save reply in original email thread
    dal.record_reply_sent(
        email_id,
        sent_reply,
    )

    # Step 11: Mark original email as answered in IMAP
    original_mailbox = _mailbox_for(
        user_id,
        original["mailbox_id"],
    )

    run_in_background(
        imap.set_flag,
        original_mailbox,
        [original["message_id"]],
        imap.ANSWERED,
        True,
    )

    # Step 12: Return reply information
    return {
        "status": "sent",
        "to": to,
        "subject": subject,
        "sent_reply": sent_reply,
    }


# ==================================================
# FORWARD EMAIL
# ==================================================

def forward_email(
    user_id: str,
    email_id: str,
    data: dict,
) -> dict:

    # Step 1: Find original email
    original = dal.find_email_doc(
        user_id,
        email_id,
    )

    if not original:
        raise SendError("Email not found")

    # Step 2: Find sending mailbox
    mailbox = _mailbox_for(
        user_id,
        data.get("mailbox_id"),
        original["mailbox_id"],
    )

    # Step 3: Prepare forwarded subject
    subject = _with_prefix(
        data.get("subject") or original.get("subject", ""),
        "Fwd:",
    )

    # Step 4: Get original recipients
    recipients = ", ".join(
        recipient.get("email", "")
        for recipient in original.get("to") or []
        if isinstance(recipient, dict)
    )

    # Step 5: Build forwarded email header
    header_lines = [
        "---------- Forwarded message ----------",
        (
            f"From: {original.get('from_name', '')} "
            f"<{original.get('from_email', '')}>"
        ),
        f"Date: {original.get('original_date') or original.get('date')}",
        f"Subject: {original.get('subject', '')}",
        f"To: {recipients}" if recipients else "",
    ]

    header = "\n".join(
        filter(None, header_lines)
    )

    # Step 6: Prepare forwarded email body
    intro = (
        data.get("body") or ""
    ).strip()

    original_body = (
        original.get("body_text") or ""
    )

    from api.controllers.mail import bodies
    stored_htmls = bodies.html_by_message(email_id)
    original_html = stored_htmls.get(original.get("message_id", "")) or ""

    if "---------- Forwarded message" in intro or "smartmail-forwarded" in intro:
        body = intro
    elif original_html:
        header_html = "<br>".join(
            f"<strong>{line.split(':', 1)[0]}:</strong> {line.split(':', 1)[1]}"
            if ":" in line and not line.startswith("---")
            else f"<strong style='color:#384BF7;'>{line}</strong>"
            for line in header_lines if line
        )
        intro_html = f"<div>{intro}</div><br><br>" if intro else ""
        body = f"""{intro_html}
<div class="smartmail-forwarded-email" style="border-left: 2px solid #384BF7; padding-left: 14px; margin-top: 16px; color: #1e293b; font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;">
  <div style="font-size: 13px; color: #64748b; margin-bottom: 14px; line-height: 1.6;">
    {header_html}
  </div>
  <div class="smartmail-original-content">
    {original_html}
  </div>
</div>"""
    elif intro:
        body = (
            f"{intro}\n\n"
            f"{header}\n\n"
            f"{original_body}"
        )
    else:
        body = (
            f"{header}\n\n"
            f"{original_body}"
        )

    # Step 7: Build email message
    msg = smtp.build_message(
        mailbox,
        data["to"],
        subject,
        body,
        cc=data.get("cc"),
    )

    # Step 8: Get original email attachments
    stored_attachments = dal.find_attachments(
        email_id
    )

    attachments = []

    # Step 9: Add attachments to forwarded email
    for attachment in stored_attachments:

        # Get attachment MIME type
        content_type = (
            attachment.get("content_type")
            or "application/octet-stream"
        )

        maintype, _, subtype = content_type.partition("/")

        # Decode and attach file
        msg.add_attachment(
            base64.b64decode(
                attachment["data_b64"]
            ),
            maintype=maintype,
            subtype=subtype or "octet-stream",
            filename=attachment["filename"],
        )

        # Prepare attachment metadata
        attachment_info = {
            key: attachment[key]
            for key in (
                "filename",
                "content_type",
                "size",
            )
        } | {
            "has_text": False
        }

        attachments.append(attachment_info)

    # Step 10: Send forwarded email
    _deliver(mailbox, msg)

    # Step 11: Save forwarded email
    doc = _record_sent(
        user_id,
        mailbox,
        msg,
        body,
        data["to"],
        data.get("cc") or [],
        attachments,
    )

    # Step 12: Store forwarded attachments
    for index, attachment in enumerate(stored_attachments):

        attachment_data = {
            key: attachment[key]
            for key in (
                "filename",
                "content_type",
                "size",
                "data_b64",
            )
        }

        attachment_data.update({
            "email_id": doc["_id"],
            "user_id": user_id,
            "mailbox_id": doc["mailbox_id"],
            "index": index,
        })

        dal.insert_email_attachment(
            attachment_data
        )

    # Step 13: Return forwarding result
    return {
        "status": "sent",
        "id": doc["_id"],
        "to": data["to"],
        "cc": data.get("cc") or [],
        "subject": subject,
    }
