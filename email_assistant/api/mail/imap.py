"""IMAP access for a stored mailbox: login, folder lookup, flags and moves."""

import logging
from contextlib import contextmanager

from imapclient import IMAPClient

from api.mail import google_oauth
from api.utils.encryption import decrypt

logger = logging.getLogger(__name__)

IMAP_TIMEOUT_SECONDS = 60

SEEN = b"\\Seen"
FLAGGED = b"\\Flagged"
ANSWERED = b"\\Answered"

# Folder lookup: RFC 6154 special-use flags first, then common names (case-insensitive).
_FOLDERS = {
    "sent": ((b"\\Sent",), ["[Gmail]/Sent Mail", "[Google Mail]/Sent Mail", "Sent Items", "Sent Messages", "Sent", "INBOX.Sent"]),
    "trash": ((b"\\Trash",), ["[Gmail]/Trash", "[Google Mail]/Trash", "Trash", "INBOX.Trash", "Deleted Items", "Deleted Messages", "Deleted", "Bin"]),
    "spam": ((b"\\Junk",), ["[Gmail]/Spam", "[Google Mail]/Spam", "Spam", "Junk", "Junk Email", "INBOX.Spam", "INBOX.Junk"]),
    "archive": ((b"\\Archive", b"\\All"), ["[Gmail]/All Mail", "[Google Mail]/All Mail", "Archive", "All Mail", "INBOX.Archive"]),
}


class MailboxConnectionError(Exception):
    """Raised with a user-friendly message when IMAP/SMTP login fails."""


def friendly_login_error(exc: Exception, is_google: bool = False) -> str:
    message = str(exc)
    if any(word in message.upper() for word in ("LOGIN", "AUTHENTICATIONFAILED", "AUTHENTICATE", "INVALID CREDENTIALS")):
        if is_google:
            return "Gmail sign-in failed. Please reconnect this mailbox with Google."
        return (
            "Login failed: check the username and password. Gmail needs an App Password "
            "(Google Account → Security → App passwords); Outlook needs IMAP enabled."
        )
    return f"Could not connect to the mail server: {message}"


def connect(host: str, port: int, secure: bool) -> IMAPClient:
    """Port 993 uses implicit TLS; other ports upgrade with STARTTLS when `secure`."""
    use_ssl = secure and port == 993
    client = IMAPClient(host, port=port, ssl=use_ssl, timeout=IMAP_TIMEOUT_SECONDS)
    if secure and not use_ssl:
        client.starttls()
    return client


def verify_credentials(host: str, port: int, secure: bool, username: str, password: str) -> None:
    try:
        client = connect(host, port, secure)
        try:
            client.login(username, password)
            client.select_folder("INBOX", readonly=True)
        finally:
            _logout(client)
    except Exception as exc:
        raise MailboxConnectionError(friendly_login_error(exc))


def _login(client: IMAPClient, mailbox: dict) -> None:
    if mailbox.get("auth_type") == "google_oauth":
        client.oauth2_login(mailbox["username"], google_oauth.access_token_for(mailbox))
    else:
        client.login(mailbox["username"], decrypt(mailbox["encrypted_password"]))


def _logout(client: IMAPClient) -> None:
    try:
        client.logout()
    except Exception:
        pass


@contextmanager
def open_mailbox(mailbox: dict):
    """Logged-in IMAPClient for a stored mailbox. Login failures raise MailboxConnectionError."""
    try:
        client = connect(mailbox["imap_host"], mailbox["imap_port"], mailbox.get("imap_secure", True))
        _login(client, mailbox)
    except MailboxConnectionError:
        raise
    except Exception as exc:
        raise MailboxConnectionError(friendly_login_error(exc, mailbox.get("auth_type") == "google_oauth"))
    try:
        yield client
    finally:
        _logout(client)


def resolve_folder(client: IMAPClient, kind: str) -> str | None:
    if kind == "inbox":
        return "INBOX"
    special_uses, names = _FOLDERS[kind]
    folders = client.list_folders()
    for special_use in special_uses:
        for flags, _delimiter, name in folders:
            if special_use in flags:
                return name
    by_lower = {name.lower(): name for _flags, _delimiter, name in folders}
    for candidate in names:
        if candidate.lower() in by_lower:
            return by_lower[candidate.lower()]
    for _flags, delimiter, name in folders:
        leaf = name.rsplit(delimiter.decode() if isinstance(delimiter, bytes) else (delimiter or "/"), 1)[-1]
        if leaf.lower() in {c.lower() for c in names}:
            return name
    return None


def find_uids(client: IMAPClient, message_ids: list[str]) -> list[int]:
    """Resolve Message-IDs to UIDs in the currently selected folder."""
    uids: set[int] = set()
    for message_id in message_ids:
        if not message_id or message_id.startswith("<sent-"):
            continue
        try:
            uids.update(client.search(["HEADER", "Message-ID", message_id]))
        except Exception as exc:
            logger.info("IMAP search for %s failed: %s", message_id, exc)
    return sorted(uids)


def set_flag(mailbox: dict, message_ids: list[str], flag: bytes, enabled: bool) -> int:
    """Add or remove a flag on messages in INBOX or Sent. Returns how many UIDs changed."""
    changed = 0
    with open_mailbox(mailbox) as client:
        remaining = list(message_ids)
        for kind in ("inbox", "sent"):
            folder = resolve_folder(client, kind)
            if not folder or not remaining:
                continue
            client.select_folder(folder)
            uids = find_uids(client, remaining)
            if uids:
                (client.add_flags if enabled else client.remove_flags)(uids, [flag])
                changed += len(uids)
    return changed


def move_messages(mailbox: dict, message_ids: list[str], destination: str, sources: tuple[str, ...]) -> int:
    """Move messages from the first source folder containing them to `destination`."""
    moved = 0
    with open_mailbox(mailbox) as client:
        target = resolve_folder(client, destination)
        if not target:
            logger.warning("No %s folder on %s", destination, mailbox.get("email"))
            return 0
        for kind in sources:
            folder = resolve_folder(client, kind)
            if not folder or folder == target:
                continue
            client.select_folder(folder)
            uids = find_uids(client, message_ids)
            if uids:
                client.move(uids, target)
                moved += len(uids)
    return moved


def append_to_sent(mailbox: dict, raw_message: bytes) -> None:
    """SMTP does not store a copy of sent mail; save one in the Sent folder.
    Gmail stores it automatically, so it is skipped there to avoid duplicates."""
    if mailbox.get("auth_type") == "google_oauth" or mailbox.get("imap_host", "").endswith("gmail.com"):
        return
    with open_mailbox(mailbox) as client:
        folder = resolve_folder(client, "sent")
        if folder:
            client.append(folder, raw_message, flags=[SEEN])
