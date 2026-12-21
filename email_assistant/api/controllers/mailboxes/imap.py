
"""IMAP operations for stored email mailboxes.

Features:
- Connect and authenticate with IMAP
- Verify mailbox credentials
- Find email folders
- Search emails by Message-ID
- Update email flags
- Move emails between folders
- Save sent emails to the Sent folder
"""

import logging
from contextlib import contextmanager

from imapclient import IMAPClient

from api.controllers.mailboxes.encryption import decrypt
from api.controllers.mailboxes import google_oauth


# --------------------------------------------------
# Configuration
# --------------------------------------------------

logger = logging.getLogger(__name__)

IMAP_TIMEOUT_SECONDS = 60

SEEN = b"\\Seen"
FLAGGED = b"\\Flagged"
ANSWERED = b"\\Answered"


# --------------------------------------------------
# IMAP Folder Names
# --------------------------------------------------

_FOLDERS = {
    "sent": (
        (b"\\Sent",),
        [
            "[Gmail]/Sent Mail",
            "[Google Mail]/Sent Mail",
            "Sent Items",
            "Sent Messages",
            "Sent",
            "INBOX.Sent",
        ],
    ),

    "trash": (
        (b"\\Trash",),
        [
            "[Gmail]/Trash",
            "[Google Mail]/Trash",
            "Trash",
            "INBOX.Trash",
            "Deleted Items",
            "Deleted Messages",
            "Deleted",
            "Bin",
        ],
    ),

    "spam": (
        (b"\\Junk",),
        [
            "[Gmail]/Spam",
            "[Google Mail]/Spam",
            "Spam",
            "Junk",
            "Junk Email",
            "INBOX.Spam",
            "INBOX.Junk",
        ],
    ),

    "archive": (
        (b"\\Archive", b"\\All"),
        [
            "[Gmail]/All Mail",
            "[Google Mail]/All Mail",
            "Archive",
            "All Mail",
            "INBOX.Archive",
        ],
    ),
}


# --------------------------------------------------
# Custom Exception
# --------------------------------------------------

class MailboxConnectionError(Exception):
    """Raised when IMAP or SMTP authentication fails."""


# ==================================================
# CONNECTION AND AUTHENTICATION
# ==================================================


def friendly_login_error(
    exc: Exception,
    is_google: bool = False,
) -> str:
    """Convert connection errors into user-friendly messages."""

    message = str(exc)

    # Check whether the error is related to authentication
    auth_errors = (
        "LOGIN",
        "AUTHENTICATIONFAILED",
        "AUTHENTICATE",
        "INVALID CREDENTIALS",
    )

    if any(word in message.upper() for word in auth_errors):

        if is_google:
            return (
                "Gmail sign-in failed. "
                "Please reconnect this mailbox with Google."
            )

        return (
            "Login failed: check the username and password. Gmail needs an App Password "
            "(Google Account → Security → App passwords); Outlook needs IMAP enabled."
        )

    return f"Could not connect to the mail server: {message}"


# --------------------------------------------------
# Connect to IMAP Server
# --------------------------------------------------

def connect(
    host: str,
    port: int,
    secure: bool,
) -> IMAPClient:
    """Connect using implicit TLS or STARTTLS."""

    # Port 993 uses implicit TLS when secure is enabled
    use_ssl = secure and port == 993

    # Create IMAP connection
    client = IMAPClient(
        host,
        port=port,
        ssl=use_ssl,
        timeout=IMAP_TIMEOUT_SECONDS,
    )

    # Upgrade other secure connections using STARTTLS
    if secure and not use_ssl:
        client.starttls()

    return client


# --------------------------------------------------
# Verify Mailbox Credentials
# --------------------------------------------------

def verify_credentials(
    host: str,
    port: int,
    secure: bool,
    username: str,
    password: str,
) -> None:

    try:
        # Connect to IMAP server
        client = connect(host, port, secure)

        try:
            # Authenticate
            client.login(username, password)

            # Verify access to INBOX
            client.select_folder(
                "INBOX",
                readonly=True,
            )

        finally:
            _logout(client)

    except Exception as exc:
        raise MailboxConnectionError(
            friendly_login_error(exc)
        )


# --------------------------------------------------
# Authenticate Stored Mailbox
# --------------------------------------------------

def _login(
    client: IMAPClient,
    mailbox: dict,
) -> None:

    # Google OAuth authentication
    if mailbox.get("auth_type") == "google_oauth":

        access_token = google_oauth.access_token_for(
            mailbox
        )

        client.oauth2_login(
            mailbox["username"],
            access_token,
        )

    # Regular username/password authentication
    else:

        password = decrypt(
            mailbox["encrypted_password"]
        )

        client.login(
            mailbox["username"],
            password,
        )


# --------------------------------------------------
# Close IMAP Connection
# --------------------------------------------------

def _logout(client: IMAPClient) -> None:

    try:
        client.logout()

    except Exception:
        pass


# --------------------------------------------------
# Open Authenticated Mailbox
# --------------------------------------------------

@contextmanager
def open_mailbox(mailbox: dict):
    """Open an authenticated IMAP connection and close it afterward."""

    try:
        # Connect to the mailbox server
        client = connect(
            mailbox["imap_host"],
            mailbox["imap_port"],
            mailbox.get("imap_secure", True),
        )

        # Authenticate mailbox
        _login(client, mailbox)

    except MailboxConnectionError:
        raise

    except Exception as exc:

        is_google = (
            mailbox.get("auth_type") == "google_oauth"
        )

        raise MailboxConnectionError(
            friendly_login_error(exc, is_google)
        )

    # Provide the connected client
    try:
        yield client

    # Close connection after use
    finally:
        _logout(client)


# ==================================================
# IMAP FOLDER RESOLUTION
# ==================================================


def resolve_folder(
    client: IMAPClient,
    kind: str,
) -> str | None:
    """Find a mailbox folder using special-use flags or common names."""

    # INBOX has a standard name
    if kind == "inbox":
        return "INBOX"

    # Get expected flags and folder names
    special_uses, names = _FOLDERS[kind]

    # Get available folders
    folders = client.list_folders()

    # Step 1: Search using IMAP special-use flags
    for special_use in special_uses:

        for flags, _delimiter, name in folders:

            if special_use in flags:
                return name

    # Step 2: Build case-insensitive folder lookup
    by_lower = {}

    for _flags, _delimiter, name in folders:
        by_lower[name.lower()] = name

    # Step 3: Search using common full folder names
    for candidate in names:

        normalized_name = candidate.lower()

        if normalized_name in by_lower:
            return by_lower[normalized_name]

    # Step 4: Search using the final folder name
    for _flags, delimiter, name in folders:

        # Determine folder separator
        separator = (
            delimiter.decode()
            if isinstance(delimiter, bytes)
            else (delimiter or "/")
        )

        # Extract final part of folder path
        leaf = name.rsplit(separator, 1)[-1]

        # Match against known folder names
        if leaf.lower() in {
            candidate.lower()
            for candidate in names
        }:
            return name

    return None


# ==================================================
# FIND EMAILS USING MESSAGE-ID
# ==================================================


def find_uids(
    client: IMAPClient,
    message_ids: list[str],
) -> list[int]:
    """Find IMAP UIDs for Message-IDs in the selected folder."""

    uids: set[int] = set()

    for message_id in message_ids:

        # Ignore empty or locally generated sent IDs
        if not message_id or message_id.startswith("<sent-"):
            continue

        try:
            # Search selected folder for Message-ID
            found = client.search([
                "HEADER",
                "Message-ID",
                message_id,
            ])

            uids.update(found)

        except Exception as exc:
            logger.info(
                "IMAP search for %s failed: %s",
                message_id,
                exc,
            )

    # Return unique UIDs in ascending order
    return sorted(uids)


# ==================================================
# UPDATE EMAIL FLAGS
# ==================================================


def set_flag(
    mailbox: dict,
    message_ids: list[str],
    flag: bytes,
    enabled: bool,
) -> int:
    """Add or remove IMAP flags in INBOX and Sent folders."""

    changed = 0

    # Open authenticated mailbox
    with open_mailbox(mailbox) as client:

        remaining = list(message_ids)

        # Check INBOX and Sent
        for kind in ("inbox", "sent"):

            folder = resolve_folder(client, kind)

            if not folder or not remaining:
                continue

            # Select folder
            client.select_folder(folder)

            # Find matching messages
            uids = find_uids(
                client,
                remaining,
            )

            if uids:

                # Add or remove the selected flag
                if enabled:
                    client.add_flags(uids, [flag])
                else:
                    client.remove_flags(uids, [flag])

                changed += len(uids)

    return changed


# ==================================================
# MOVE EMAILS BETWEEN FOLDERS
# ==================================================


def move_messages(
    mailbox: dict,
    message_ids: list[str],
    destination: str,
    sources: tuple[str, ...],
) -> int:
    """Move matching messages from source folders to a destination."""

    moved = 0

    with open_mailbox(mailbox) as client:

        # Find destination folder
        target = resolve_folder(
            client,
            destination,
        )

        # Stop if destination folder does not exist
        if not target:

            logger.warning(
                "No %s folder on %s",
                destination,
                mailbox.get("email"),
            )

            return 0

        # Check each source folder
        for kind in sources:

            folder = resolve_folder(
                client,
                kind,
            )

            # Skip missing folders and the destination itself
            if not folder or folder == target:
                continue

            # Select source folder
            client.select_folder(folder)

            # Find matching emails
            uids = find_uids(
                client,
                message_ids,
            )

            # Move found emails
            if uids:

                client.move(
                    uids,
                    target,
                )

                moved += len(uids)

    return moved


# ==================================================
# SAVE SENT EMAIL
# ==================================================


def append_to_sent(
    mailbox: dict,
    raw_message: bytes,
) -> None:
    """Save a sent email in the IMAP Sent folder.

    Gmail automatically saves sent messages,
    so manual saving is skipped for Gmail.
    """

    # Skip Gmail OAuth mailboxes
    is_google = (
        mailbox.get("auth_type") == "google_oauth"
    )

    # Skip Gmail IMAP servers
    is_gmail_server = (
        mailbox.get("imap_host", "").endswith("gmail.com")
    )

    if is_google or is_gmail_server:
        return

    # Open mailbox connection
    with open_mailbox(mailbox) as client:

        # Find Sent folder
        folder = resolve_folder(
            client,
            "sent",
        )

        # Append the email if Sent folder exists
        if folder:
            client.append(
                folder,
                raw_message,
                flags=[SEEN],
            )
