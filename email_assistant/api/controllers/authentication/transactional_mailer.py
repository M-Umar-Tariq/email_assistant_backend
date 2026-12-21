"""Send transactional mail (password reset) via system SMTP settings."""

import logging
import smtplib
from email.message import EmailMessage
from email.utils import formataddr

from django.conf import settings

logger = logging.getLogger(__name__)

SMTP_TIMEOUT_SECONDS = 30


class EmailDeliveryError(Exception):
    pass


def system_email_configured() -> bool:
    return bool(settings.SYSTEM_SMTP_HOST and settings.SYSTEM_EMAIL_FROM)


def send_system_email(*, to: str, subject: str, text_body: str, html_body: str) -> None:
    if not system_email_configured():
        raise EmailDeliveryError(
            "Transactional email is not configured. Set SYSTEM_SMTP_HOST and SYSTEM_EMAIL_FROM in .env."
        )

    message = EmailMessage()
    message["Subject"] = subject
    message["From"] = formataddr(
        (settings.SYSTEM_EMAIL_FROM_NAME, settings.SYSTEM_EMAIL_FROM),
    )
    message["To"] = to
    message.set_content(text_body)
    message.add_alternative(html_body, subtype="html")

    user = (settings.SYSTEM_SMTP_USER or "").strip()
    # Gmail app passwords are 16 chars; copies often include spaces.
    password = (settings.SYSTEM_SMTP_PASSWORD or "").replace(" ", "")

    try:
        if settings.SYSTEM_SMTP_PORT == 465:
            smtp = smtplib.SMTP_SSL(
                settings.SYSTEM_SMTP_HOST,
                settings.SYSTEM_SMTP_PORT,
                timeout=SMTP_TIMEOUT_SECONDS,
            )
        else:
            smtp = smtplib.SMTP(
                settings.SYSTEM_SMTP_HOST,
                settings.SYSTEM_SMTP_PORT,
                timeout=SMTP_TIMEOUT_SECONDS,
            )
        with smtp:
            smtp.ehlo()
            if settings.SYSTEM_SMTP_PORT != 465 and settings.SYSTEM_SMTP_USE_TLS:
                smtp.starttls()
                smtp.ehlo()
            if user and password:
                smtp.login(user, password)
            smtp.send_message(message)
    except (OSError, smtplib.SMTPException) as exc:
        logger.exception("Failed to send system email to %s", to)
        raise EmailDeliveryError("Could not send email. Try again later.") from exc