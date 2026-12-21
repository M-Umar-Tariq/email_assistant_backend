
"""Build and send emails using SMTP."""

import base64
import smtplib

from email.message import EmailMessage
from email.utils import formataddr, formatdate, make_msgid

from api.controllers.mailboxes.encryption import decrypt
from api.controllers.mailboxes import google_oauth
from api.controllers.mailboxes.imap import (
    MailboxConnectionError,
    friendly_login_error,
)


# --------------------------------------------------
# Configuration
# --------------------------------------------------

SMTP_TIMEOUT_SECONDS = 30


# --------------------------------------------------
# Convert HTML to Readable Plain Text
# --------------------------------------------------

def html_to_plain_text(html: str) -> str:
    """Extract clean readable plain text from HTML content without raw tags."""
    import html as html_lib
    import re

    text = html or ""
    text = re.sub(r"<style\b[^>]*>[\s\S]*?</style>", "", text, flags=re.IGNORECASE)
    text = re.sub(r"<script\b[^>]*>[\s\S]*?</script>", "", text, flags=re.IGNORECASE)
    text = re.sub(r"<head\b[^>]*>[\s\S]*?</head>", "", text, flags=re.IGNORECASE)
    text = re.sub(r"<!--[\s\S]*?-->", "", text)
    text = re.sub(r"<!DOCTYPE[^>]*>", "", text, flags=re.IGNORECASE)
    text = re.sub(r"<(br|hr)\s*/?>", "\n", text, flags=re.IGNORECASE)
    text = re.sub(r"</(p|div|tr|h[1-6]|table|blockquote)>", "\n", text, flags=re.IGNORECASE)
    text = re.sub(r"<li\b[^>]*>", "• ", text, flags=re.IGNORECASE)
    text = re.sub(r"</li>", "\n", text, flags=re.IGNORECASE)
    text = re.sub(r"<td\b[^>]*>", "  ", text, flags=re.IGNORECASE)
    text = re.sub(r"<[^>]+>", "", text)

    text = html_lib.unescape(text)

    lines = [line.strip() for line in text.split("\n")]
    res = []
    prev_empty = False
    for line in lines:
        if not line:
            if not prev_empty and res:
                res.append("")
                prev_empty = True
        else:
            res.append(line)
            prev_empty = False
    return "\n".join(res).strip()


# --------------------------------------------------
# Build Email Message
# --------------------------------------------------

def build_message(
    mailbox: dict,
    to: list[str],
    subject: str,
    body: str,
    cc: list[str] | None = None,
    in_reply_to: str | None = None,
    references: list[str] | None = None,
    html_body: str | None = None,
) -> EmailMessage:

    # Get sender's email domain
    domain = mailbox["email"].split("@", 1)[-1]

    # Create email message
    msg = EmailMessage()

    # Set sender and recipients
    msg["From"] = formataddr((
        mailbox.get("name") or "",
        mailbox["email"],
    ))

    msg["To"] = ", ".join(to)

    if cc:
        msg["Cc"] = ", ".join(cc)

    # Set email headers
    msg["Subject"] = subject
    msg["Date"] = formatdate(localtime=False)
    msg["Message-ID"] = make_msgid(domain=domain)

    # Add threading headers for replies
    if in_reply_to:
        msg["In-Reply-To"] = in_reply_to

        msg["References"] = " ".join([
            *(references or []),
            in_reply_to,
        ])

    # Check if body is HTML or explicit html_body provided
    import re
    is_html = bool(html_body) or bool(
        re.search(r"<(br|p|div|b|i|u|h[1-6]|table|a|html)\b", body or "", re.IGNORECASE)
    )

    if is_html:
        actual_html = html_body or body
        # Clean text for text/plain fallback
        plain_text = html_to_plain_text(actual_html) if not html_body else body
        msg.set_content(plain_text or "(no content)")
        msg.add_alternative(actual_html, subtype="html")
    else:
        # Set plain email body
        msg.set_content(body or "")

    return msg


# --------------------------------------------------
# Authenticate SMTP Connection
# --------------------------------------------------

def _authenticate(
    server: smtplib.SMTP,
    mailbox: dict,
) -> None:

    # Google OAuth authentication
    if mailbox.get("auth_type") == "google_oauth":

        # Get valid Google access token
        token = google_oauth.access_token_for(mailbox)

        # Prepare XOAUTH2 credentials
        auth_string = (
            f"user={mailbox['username']}"
            f"\x01auth=Bearer {token}\x01\x01"
        )

        # Encode credentials using Base64
        auth = base64.b64encode(
            auth_string.encode()
        ).decode()

        # Authenticate with Gmail SMTP
        code, response = server.docmd(
            "AUTH",
            f"XOAUTH2 {auth}",
        )

        # Check authentication response
        if code != 235:
            raise smtplib.SMTPAuthenticationError(
                code,
                response,
            )

    # Standard username/password authentication
    else:

        password = decrypt(
            mailbox["encrypted_password"]
        )

        server.login(
            mailbox["username"],
            password,
        )


# --------------------------------------------------
# Send Email Through SMTP
# --------------------------------------------------

def send(
    mailbox: dict,
    msg: EmailMessage,
) -> None:
    """Send an email and report authentication or recipient errors."""

    # Get SMTP configuration
    host = mailbox["smtp_host"]
    port = mailbox["smtp_port"]
    secure = mailbox.get("smtp_secure", True)

    # Step 1: Connect to SMTP server
    try:

        # Port 465 uses implicit TLS
        if secure and port == 465:

            server = smtplib.SMTP_SSL(
                host,
                port,
                timeout=SMTP_TIMEOUT_SECONDS,
            )

        else:

            server = smtplib.SMTP(
                host,
                port,
                timeout=SMTP_TIMEOUT_SECONDS,
            )

            # Upgrade connection using STARTTLS
            if secure:
                server.starttls()

    except (OSError, smtplib.SMTPException) as exc:
        raise MailboxConnectionError(
            f"Could not connect to the SMTP server: {exc}"
        )

    # Step 2: Authenticate and send email
    try:

        # Authenticate SMTP connection
        try:
            _authenticate(
                server,
                mailbox,
            )

        except smtplib.SMTPAuthenticationError as exc:

            is_google = (
                mailbox.get("auth_type") == "google_oauth"
            )

            message = friendly_login_error(
                Exception(f"LOGIN {exc}"),
                is_google,
            )

            raise MailboxConnectionError(message)

        # Send email
        try:
            refused = server.send_message(msg) or {}

        except smtplib.SMTPRecipientsRefused as exc:
            refused = exc.recipients

    # Step 3: Close SMTP connection
    finally:

        try:
            server.quit()

        except smtplib.SMTPException:
            pass

    # Step 4: Check refused recipients
    if refused:

        details = ", ".join(
            f"{address}: {reason}"
            for address, reason in refused.items()
        )

        raise ValueError(
            f"The mail server refused recipient(s): {details}"
        )
