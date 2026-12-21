
"""Services for mailbox management and Google OAuth connections."""

from datetime import datetime, timezone

from api.controllers.mailboxes import dal
from api.controllers.mailboxes.encryption import encrypt
from api.controllers.mailboxes import google_oauth, imap


# --------------------------------------------------
# Custom Exception
# --------------------------------------------------

class MailboxError(Exception):
    pass


# --------------------------------------------------
# Reuse Existing DAL Functions
# --------------------------------------------------

find_mailbox = dal.find_mailbox_by_id
default_mailbox = dal.find_default_mailbox


# --------------------------------------------------
# List User Mailboxes
# --------------------------------------------------

def list_mailboxes(user_id: str) -> list[dict]:

    # Reset any stuck synchronization processes
    dal.reset_stuck_syncs(user_id)

    # Get user's mailboxes
    mailboxes = dal.list_user_mailboxes(user_id)

    # Add email counts to each mailbox
    results = []

    for mailbox in mailboxes:
        results.append(
            _with_counts(mailbox)
        )

    return results


# --------------------------------------------------
# Get Mailbox Details
# --------------------------------------------------

def get_mailbox(
    user_id: str,
    mailbox_id: str,
) -> dict | None:

    # Find mailbox
    mailbox = find_mailbox(
        user_id,
        mailbox_id,
    )

    if not mailbox:
        return None

    # Add mailbox email statistics
    return _with_counts(mailbox)


# --------------------------------------------------
# Check for Duplicate Mailbox
# --------------------------------------------------

def _ensure_unique(
    user_id: str,
    email: str,
) -> None:

    # Check whether mailbox already exists
    existing = dal.find_mailbox_by_email(
        user_id,
        email,
    )

    if existing:
        raise MailboxError(
            "This mailbox is already connected."
        )


# --------------------------------------------------
# Create IMAP Mailbox
# --------------------------------------------------

def create_mailbox(
    user_id: str,
    data: dict,
) -> dict:

    # Normalize email address
    email = data["email"].strip().lower()

    # Check for duplicate mailbox
    _ensure_unique(user_id, email)

    # Verify IMAP login credentials
    imap.verify_credentials(
        data["imap_host"],
        data["imap_port"],
        data["imap_secure"],
        data["username"],
        data["password"],
    )

    # Get current UTC time
    now = datetime.now(timezone.utc)

    # Prepare mailbox document
    mailbox = {
        "user_id": user_id,
        "name": data["name"].strip(),
        "email": email,
        "color": data["color"],

        # IMAP settings
        "imap_host": data["imap_host"].strip(),
        "imap_port": data["imap_port"],
        "imap_secure": data["imap_secure"],

        # SMTP settings
        "smtp_host": data["smtp_host"].strip(),
        "smtp_port": data["smtp_port"],
        "smtp_secure": data["smtp_secure"],

        # Authentication
        "username": data["username"].strip(),
        "auth_type": "password",
        "encrypted_password": encrypt(data["password"]),

        # Synchronization
        "sync_status": "pending",
        "last_sync_at": None,

        # Timestamps
        "created_at": now,
        "updated_at": now,
    }

    # Save mailbox in database
    mailbox["_id"] = dal.insert_mailbox(mailbox)

    # Return mailbox with email counts
    return _with_counts(mailbox)


# --------------------------------------------------
# Connect Google Mailbox
# --------------------------------------------------

def connect_google_mailbox(
    code: str,
    state: str,
) -> dict:
    """Complete Google OAuth and create or reconnect a Gmail mailbox."""

    # Step 1: Read OAuth state
    payload = google_oauth.payload_from_state(state)

    user_id = payload["user_id"]

    custom_name = (
        payload.get("name") or ""
    ).strip()

    custom_color = (
        payload.get("color") or ""
    ).strip()

    # Step 2: Exchange authorization code for tokens
    tokens = google_oauth.exchange_code(code)

    access_token = (
        tokens.get("access_token") or ""
    ).strip()

    refresh_token = (
        tokens.get("refresh_token") or ""
    ).strip()

    # Step 3: Validate required tokens
    if not access_token or not refresh_token:
        raise MailboxError(
            "Google did not return the required tokens."
        )

    # Step 4: Get Google account information
    profile = google_oauth.fetch_userinfo(
        access_token
    )

    email = (
        profile.get("email") or ""
    ).strip().lower()

    if not email:
        raise MailboxError(
            "Google account email not found."
        )

    # Step 5: Prepare Google mailbox fields
    now = datetime.now(timezone.utc)

    fields = {
        "email": email,

        # Gmail server settings
        **google_oauth.GMAIL_SERVERS,

        "username": email,
        "auth_type": "google_oauth",
        "provider": "gmail",
        "updated_at": now,

        # OAuth tokens
        **google_oauth.token_fields(
            access_token,
            tokens.get("expires_in"),
            refresh_token,
        ),
    }

    # Step 6: Check whether mailbox already exists
    existing = dal.find_mailbox_by_email(
        user_id,
        email,
    )

    if existing:

        # Update mailbox name if provided
        if custom_name:
            fields["name"] = custom_name

        # Update mailbox color if provided
        if custom_color:
            fields["color"] = custom_color

        # Reconnect existing mailbox
        dal.update_mailbox_fields(
            existing["_id"],
            fields,
        )

        # Return updated mailbox details
        updated_mailbox = {
            **existing,
            **fields,
        }

        return _serialize(updated_mailbox)

    # Step 7: Determine new mailbox name
    default_name = (
        (profile.get("name") or "").strip()
        or email.split("@")[0]
    )

    # Step 8: Create new Gmail mailbox
    mailbox = {
        **fields,

        "user_id": user_id,
        "name": custom_name or default_name,
        "color": custom_color or "#0ea5e9",
        "encrypted_password": "",

        "sync_status": "pending",
        "last_sync_at": None,
        "created_at": now,
    }

    # Step 9: Save mailbox
    mailbox["_id"] = dal.insert_mailbox(mailbox)

    # Step 10: Return mailbox information
    return _serialize(mailbox)


# --------------------------------------------------
# Update Mailbox
# --------------------------------------------------

def update_mailbox(
    user_id: str,
    mailbox_id: str,
    data: dict,
) -> dict | None:

    # Find existing mailbox
    mailbox = find_mailbox(
        user_id,
        mailbox_id,
    )

    if not mailbox:
        return None

    # Prepare fields for update
    updates = {
        **data,
        "updated_at": datetime.now(timezone.utc),
    }

    # Update mailbox in database
    dal.update_mailbox_fields(
        mailbox["_id"],
        updates,
    )

    # Return updated mailbox information
    return get_mailbox(
        user_id,
        mailbox_id,
    )


# --------------------------------------------------
# Delete Mailbox
# --------------------------------------------------

def delete_mailbox(
    user_id: str,
    mailbox_id: str,
) -> bool:

    # Find existing mailbox
    mailbox = find_mailbox(
        user_id,
        mailbox_id,
    )

    if not mailbox:
        return False

    # Delete mailbox and related records
    dal.delete_mailbox_cascade(
        user_id,
        mailbox,
    )

    return True


# --------------------------------------------------
# Add Email Counts to Mailbox
# --------------------------------------------------

def _with_counts(doc: dict) -> dict:

    user_id = doc["user_id"]
    mailbox_id = str(doc["_id"])

    # Get mailbox email statistics
    total, unread = dal.mailbox_email_stats(
        user_id,
        mailbox_id,
    )

    # Serialize mailbox
    result = _serialize(doc)

    # Add email counts
    result["total_emails"] = total
    result["unread"] = unread

    return result


# --------------------------------------------------
# Serialize Mailbox
# --------------------------------------------------

def _serialize(doc: dict) -> dict:
    """Convert mailbox document into an API response."""

    return {
        "id": str(doc["_id"]),
        "name": doc.get("name", ""),
        "email": doc.get("email", ""),
        "color": doc.get("color", "#0ea5e9"),

        # Provider information
        "provider": doc.get("provider", "imap"),
        "auth_type": doc.get("auth_type", "password"),

        # IMAP settings
        "imap_host": doc.get("imap_host", ""),
        "imap_port": doc.get("imap_port", 993),
        "imap_secure": doc.get("imap_secure", True),

        # SMTP settings
        "smtp_host": doc.get("smtp_host", ""),
        "smtp_port": doc.get("smtp_port", 587),
        "smtp_secure": doc.get("smtp_secure", True),

        # Mailbox username
        "username": doc.get("username", ""),

        # Synchronization information
        "last_sync_at": doc.get("last_sync_at"),
        "last_sync_error": doc.get("last_sync_error"),
        "sync_status": doc.get("sync_status", "pending"),
        "sync_total_fetched": int(
            doc.get("sync_total_fetched") or 0
        ),
        "sync_processed": int(
            doc.get("sync_processed") or 0
        ),

        "created_at": doc.get("created_at"),
    }
