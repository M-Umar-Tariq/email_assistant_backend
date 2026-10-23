"""Google OAuth for Gmail mailboxes (IMAP/SMTP via XOAUTH2)."""

import json
import urllib.parse
import urllib.request
import uuid
from datetime import datetime, timedelta, timezone

from django.conf import settings
from django.core import signing

from api.utils.encryption import decrypt, encrypt
from database.db import mailboxes_col

_STATE_SALT = "google-oauth-state"
_TOKEN_URL = "https://oauth2.googleapis.com/token"


def is_configured() -> bool:
    return bool(settings.GOOGLE_CLIENT_ID and settings.GOOGLE_CLIENT_SECRET and settings.GOOGLE_REDIRECT_URI)


def build_auth_url(user_id: str) -> str:
    if not is_configured():
        raise ValueError("Google OAuth is not configured on the server.")
    state = signing.dumps({"user_id": user_id, "nonce": str(uuid.uuid4())}, salt=_STATE_SALT)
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
    return f"https://accounts.google.com/o/oauth2/v2/auth?{urllib.parse.urlencode(params)}"


def user_id_from_state(state: str) -> str:
    """Validate the signed OAuth state (15 minute lifetime) and return its user id."""
    payload = signing.loads(state, salt=_STATE_SALT, max_age=900)
    user_id = str(payload.get("user_id") or "").strip()
    if not user_id:
        raise ValueError("Invalid OAuth state.")
    return user_id


def _post_form(url: str, fields: dict) -> dict:
    request = urllib.request.Request(
        url,
        data=urllib.parse.urlencode(fields).encode("utf-8"),
        headers={"Content-Type": "application/x-www-form-urlencoded"},
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=20) as response:
        return json.loads(response.read().decode("utf-8"))


def exchange_code(code: str) -> dict:
    return _post_form(_TOKEN_URL, {
        "code": code,
        "client_id": settings.GOOGLE_CLIENT_ID,
        "client_secret": settings.GOOGLE_CLIENT_SECRET,
        "redirect_uri": settings.GOOGLE_REDIRECT_URI,
        "grant_type": "authorization_code",
    })


def fetch_userinfo(access_token: str) -> dict:
    request = urllib.request.Request(
        "https://www.googleapis.com/oauth2/v2/userinfo",
        headers={"Authorization": f"Bearer {access_token}"},
    )
    with urllib.request.urlopen(request, timeout=20) as response:
        return json.loads(response.read().decode("utf-8"))


def token_fields(access_token: str, expires_in, refresh_token: str | None = None) -> dict:
    """Mailbox fields that store (encrypted) OAuth tokens."""
    expires_at = datetime.now(timezone.utc) + timedelta(seconds=max(int(expires_in or 3600) - 30, 60))
    fields = {
        "google_encrypted_access_token": encrypt(access_token),
        "google_access_token_expires_at": expires_at,
    }
    if refresh_token:
        fields["google_encrypted_refresh_token"] = encrypt(refresh_token)
    return fields


def _is_expired(expires_at) -> bool:
    if isinstance(expires_at, str):  # stored as ISO string by older versions
        try:
            expires_at = datetime.fromisoformat(expires_at)
        except ValueError:
            return True
    if not isinstance(expires_at, datetime):
        return True
    if expires_at.tzinfo is None:
        expires_at = expires_at.replace(tzinfo=timezone.utc)
    return expires_at <= datetime.now(timezone.utc) + timedelta(seconds=30)


def access_token_for(mailbox: dict) -> str:
    """Return a valid access token for a Gmail mailbox, refreshing it when needed."""
    cached = mailbox.get("google_encrypted_access_token")
    if cached and not _is_expired(mailbox.get("google_access_token_expires_at")):
        return decrypt(cached)
    encrypted_refresh = mailbox.get("google_encrypted_refresh_token")
    if not encrypted_refresh:
        raise RuntimeError("Gmail connection expired. Please reconnect this mailbox with Google.")
    refreshed = _post_form(_TOKEN_URL, {
        "refresh_token": decrypt(encrypted_refresh),
        "client_id": settings.GOOGLE_CLIENT_ID,
        "client_secret": settings.GOOGLE_CLIENT_SECRET,
        "grant_type": "refresh_token",
    })
    access_token = (refreshed.get("access_token") or "").strip()
    if not access_token:
        raise RuntimeError("Gmail connection expired. Please reconnect this mailbox with Google.")
    fields = token_fields(access_token, refreshed.get("expires_in"))
    mailboxes_col().update_one({"_id": mailbox["_id"]}, {"$set": fields})
    mailbox.update(fields)
    return access_token
