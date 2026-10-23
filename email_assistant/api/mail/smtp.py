"""Build and send outgoing messages through a mailbox's SMTP server."""

import base64
import smtplib
from email.message import EmailMessage
from email.utils import formataddr, formatdate, make_msgid

from api.mail import google_oauth
from api.mail.imap import MailboxConnectionError, friendly_login_error
from api.utils.encryption import decrypt

SMTP_TIMEOUT_SECONDS = 30


def build_message(
    mailbox: dict,
    to: list[str],
    subject: str,
    body: str,
    cc: list[str] | None = None,
    in_reply_to: str | None = None,
    references: list[str] | None = None,
) -> EmailMessage:
    domain = mailbox["email"].split("@", 1)[-1]
    msg = EmailMessage()
    msg["From"] = formataddr((mailbox.get("name") or "", mailbox["email"]))
    msg["To"] = ", ".join(to)
    if cc:
        msg["Cc"] = ", ".join(cc)
    msg["Subject"] = subject
    msg["Date"] = formatdate(localtime=False)
    msg["Message-ID"] = make_msgid(domain=domain)
    if in_reply_to:
        msg["In-Reply-To"] = in_reply_to
        msg["References"] = " ".join([*(references or []), in_reply_to])
    msg.set_content(body)
    return msg


def _authenticate(server: smtplib.SMTP, mailbox: dict) -> None:
    if mailbox.get("auth_type") == "google_oauth":
        token = google_oauth.access_token_for(mailbox)
        auth = base64.b64encode(f"user={mailbox['username']}\x01auth=Bearer {token}\x01\x01".encode()).decode()
        code, response = server.docmd("AUTH", f"XOAUTH2 {auth}")
        if code != 235:
            raise smtplib.SMTPAuthenticationError(code, response)
    else:
        server.login(mailbox["username"], decrypt(mailbox["encrypted_password"]))


def send(mailbox: dict, msg: EmailMessage) -> None:
    """Send via SMTP. Raises MailboxConnectionError for login problems and ValueError when
    any recipient is refused (smtplib only raises if *all* recipients are refused)."""
    host, port = mailbox["smtp_host"], mailbox["smtp_port"]
    secure = mailbox.get("smtp_secure", True)
    try:
        if secure and port == 465:
            server = smtplib.SMTP_SSL(host, port, timeout=SMTP_TIMEOUT_SECONDS)
        else:
            server = smtplib.SMTP(host, port, timeout=SMTP_TIMEOUT_SECONDS)
            if secure:
                server.starttls()
    except (OSError, smtplib.SMTPException) as exc:
        raise MailboxConnectionError(f"Could not connect to the SMTP server: {exc}")

    try:
        try:
            _authenticate(server, mailbox)
        except smtplib.SMTPAuthenticationError as exc:
            raise MailboxConnectionError(friendly_login_error(
                Exception(f"LOGIN {exc}"), mailbox.get("auth_type") == "google_oauth",
            ))
        try:
            refused = server.send_message(msg) or {}
        except smtplib.SMTPRecipientsRefused as exc:
            refused = exc.recipients
    finally:
        try:
            server.quit()
        except smtplib.SMTPException:
            pass

    if refused:
        details = ", ".join(f"{address}: {reason}" for address, reason in refused.items())
        raise ValueError(f"The mail server refused recipient(s): {details}")
