
"""Google OAuth authentication for Gmail mailboxes.

Supports:
- Google OAuth authorization
- Access and refresh tokens
- Gmail IMAP/SMTP connections
- Token encryption
- Automatic access token refresh
"""

import json
import urllib.parse
import urllib.request
import uuid

from datetime import datetime, timedelta, timezone

from django.conf import settings
from django.core import signing

from api.controllers.mailboxes.encryption import decrypt, encrypt
from database.db import mailboxes_col


# --------------------------------------------------
# Configuration
# --------------------------------------------------

_STATE_SALT = "google-oauth-state"

STATE_MAX_AGE_SECONDS = 900

TOKEN_URL = "https://oauth2.googleapis.com/token"
AUTH_URL = "https://accounts.google.com/o/oauth2/v2/auth"
USERINFO_URL = "https://www.googleapis.com/oauth2/v2/userinfo"

HTTP_TIMEOUT_SECONDS = 20

TOKEN_EXPIRY_MARGIN_SECONDS = 30
MIN_TOKEN_LIFETIME_SECONDS = 60
DEFAULT_TOKEN_LIFETIME_SECONDS = 3600


# --------------------------------------------------
# Gmail Server Settings
# --------------------------------------------------

GMAIL_SERVERS = {
    "imap_host": "imap.gmail.com",
    "imap_port": 993,
    "imap_secure": True,

    "smtp_host": "smtp.gmail.com",
    "smtp_port": 587,
    "smtp_secure": True,
}


# ==================================================
# GOOGLE OAUTH CONFIGURATION
# ==================================================

def is_configured() -> bool:
    """Check whether Google OAuth credentials are configured."""

    return bool(
        settings.GOOGLE_CLIENT_ID
        and settings.GOOGLE_CLIENT_SECRET
        and settings.GOOGLE_REDIRECT_URI
    )


# --------------------------------------------------
# Generate Google Authorization URL
# --------------------------------------------------

def build_auth_url(
    user_id: str,
    name: str = "",
    color: str = "",
) -> str:
    """Generate the URL for connecting a Gmail account."""

    # Step 1: Verify Google OAuth configuration
    if not is_configured():
        raise ValueError(
            "Google OAuth is not configured on the server."
        )

    # Step 2: Prepare OAuth state
    state_payload = {
        "user_id": user_id,
        "nonce": str(uuid.uuid4()),
    }

    # Include optional mailbox name
    if name:
        state_payload["name"] = name.strip()

    # Include optional mailbox color
    if color:
        state_payload["color"] = color.strip()

    # Step 3: Sign the state
    state = signing.dumps(
        state_payload,
        salt=_STATE_SALT,
    )

    # Step 4: Prepare authorization parameters
    params = {
        "client_id": settings.GOOGLE_CLIENT_ID,
        "redirect_uri": settings.GOOGLE_REDIRECT_URI,
        "response_type": "code",
        "scope": settings.GOOGLE_OAUTH_SCOPES.strip(),
        "access_type": "offline",
        "include_granted_scopes": "true",
        "prompt": "consent",
        "state": state,
    }

    # Step 5: Generate authorization URL
    query = urllib.parse.urlencode(params)

    return f"{AUTH_URL}?{query}"


# ==================================================
# OAUTH STATE VALIDATION
# ==================================================

def payload_from_state(state: str) -> dict:
    """Validate signed OAuth state and return its payload."""

    # Decode and validate the signed state
    payload = signing.loads(
        state,
        salt=_STATE_SALT,
        max_age=STATE_MAX_AGE_SECONDS,
    )

    # Extract user ID
    user_id = str(
        payload.get("user_id") or ""
    ).strip()

    # Reject state without a user ID
    if not user_id:
        raise ValueError("Invalid OAuth state.")

    return payload


# --------------------------------------------------
# Get User ID from OAuth State
# --------------------------------------------------

def user_id_from_state(state: str) -> str:
    """Return the user ID from a validated OAuth state."""

    payload = payload_from_state(state)

    return payload["user_id"]


# ==================================================
# GOOGLE HTTP REQUESTS
# ==================================================

def _post_form(url: str, fields: dict) -> dict:
    """Send form data to Google and return the JSON response."""

    # Encode form fields
    encoded_data = urllib.parse.urlencode(
        fields
    ).encode("utf-8")

    # Build POST request
    request = urllib.request.Request(
        url,
        data=encoded_data,
        headers={
            "Content-Type": "application/x-www-form-urlencoded"
        },
        method="POST",
    )

    # Send request and parse response
    with urllib.request.urlopen(
        request,
        timeout=HTTP_TIMEOUT_SECONDS,
    ) as response:

        content = response.read().decode("utf-8")

        return json.loads(content)


# --------------------------------------------------
# Exchange Authorization Code for Tokens
# --------------------------------------------------

def exchange_code(code: str) -> dict:
    """Exchange a Google authorization code for OAuth tokens."""

    fields = {
        "code": code,
        "client_id": settings.GOOGLE_CLIENT_ID,
        "client_secret": settings.GOOGLE_CLIENT_SECRET,
        "redirect_uri": settings.GOOGLE_REDIRECT_URI,
        "grant_type": "authorization_code",
    }

    return _post_form(
        TOKEN_URL,
        fields,
    )


# --------------------------------------------------
# Fetch Google User Information
# --------------------------------------------------

def fetch_userinfo(access_token: str) -> dict:
    """Retrieve the Google account profile."""

    # Prepare authenticated request
    request = urllib.request.Request(
        USERINFO_URL,
        headers={
            "Authorization": f"Bearer {access_token}"
        },
    )

    # Fetch account information
    with urllib.request.urlopen(
        request,
        timeout=HTTP_TIMEOUT_SECONDS,
    ) as response:

        content = response.read().decode("utf-8")

        return json.loads(content)


# ==================================================
# TOKEN STORAGE
# ==================================================

def token_fields(
    access_token: str,
    expires_in,
    refresh_token: str | None = None,
) -> dict:
    """Prepare encrypted OAuth tokens for MongoDB storage."""

    # Step 1: Calculate token lifetime
    lifetime = (
        int(expires_in or DEFAULT_TOKEN_LIFETIME_SECONDS)
        - TOKEN_EXPIRY_MARGIN_SECONDS
    )

    # Step 2: Calculate expiration timestamp
    expires_at = datetime.now(timezone.utc) + timedelta(
        seconds=max(
            lifetime,
            MIN_TOKEN_LIFETIME_SECONDS,
        )
    )

    # Step 3: Encrypt access token
    fields = {
        "google_encrypted_access_token": encrypt(
            access_token
        ),
        "google_access_token_expires_at": expires_at,
    }

    # Step 4: Encrypt refresh token when provided
    if refresh_token:
        fields["google_encrypted_refresh_token"] = encrypt(
            refresh_token
        )

    return fields


# ==================================================
# CHECK TOKEN EXPIRATION
# ==================================================

def _is_expired(expires_at) -> bool:
    """Check whether an access token has expired or is near expiry."""

    # Step 1: Convert older ISO string timestamps
    if isinstance(expires_at, str):

        try:
            expires_at = datetime.fromisoformat(
                expires_at
            )

        except ValueError:
            return True

    # Step 2: Reject invalid timestamps
    if not isinstance(expires_at, datetime):
        return True

    # Step 3: Treat timestamps without timezone as UTC
    if expires_at.tzinfo is None:
        expires_at = expires_at.replace(
            tzinfo=timezone.utc
        )

    # Step 4: Check expiration with safety margin
    expiration_limit = (
        datetime.now(timezone.utc)
        + timedelta(seconds=TOKEN_EXPIRY_MARGIN_SECONDS)
    )

    return expires_at <= expiration_limit


# ==================================================
# GET VALID GOOGLE ACCESS TOKEN
# ==================================================

def access_token_for(mailbox: dict) -> str:
    """Return a valid access token, refreshing it when necessary."""

    # Step 1: Check existing access token
    cached = mailbox.get(
        "google_encrypted_access_token"
    )

    expires_at = mailbox.get(
        "google_access_token_expires_at"
    )

    # Step 2: Reuse token if it is still valid
    if cached and not _is_expired(expires_at):
        return decrypt(cached)

    # Step 3: Get encrypted refresh token
    encrypted_refresh = mailbox.get(
        "google_encrypted_refresh_token"
    )

    if not encrypted_refresh:
        raise RuntimeError(
            "Gmail connection expired. Please reconnect this mailbox with Google."
        )

    # Step 4: Request a new access token
    fields = {
        "refresh_token": decrypt(encrypted_refresh),
        "client_id": settings.GOOGLE_CLIENT_ID,
        "client_secret": settings.GOOGLE_CLIENT_SECRET,
        "grant_type": "refresh_token",
    }

    refreshed = _post_form(
        TOKEN_URL,
        fields,
    )

    # Step 5: Extract new access token
    access_token = (
        refreshed.get("access_token") or ""
    ).strip()

    if not access_token:
        raise RuntimeError(
            "Gmail connection expired. Please reconnect this mailbox with Google."
        )

    # Step 6: Prepare encrypted token fields
    fields = token_fields(
        access_token,
        refreshed.get("expires_in"),
    )

    # Step 7: Update tokens in MongoDB
    mailboxes_col().update_one(
        {"_id": mailbox["_id"]},
        {"$set": fields},
    )

    # Step 8: Update mailbox data in memory
    mailbox.update(fields)

    # Step 9: Return new access token
    return access_token
