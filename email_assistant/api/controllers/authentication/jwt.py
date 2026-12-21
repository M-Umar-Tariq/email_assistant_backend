"""
JWT authentication: token helpers and the `jwt_required` / `admin_required`
decorators for function-based DRF views. Both decorators set `request.user_id`.
"""

import uuid
from datetime import datetime, timezone
from functools import wraps

import jwt
from bson import ObjectId
from bson.errors import InvalidId
from django.conf import settings
from rest_framework import status

from api.http import error_response
from database.db import refresh_tokens_col, users_col


def user_is_admin(user_doc: dict | None) -> bool:
    if not user_doc:
        return False
    if user_doc.get("is_admin") is True:
        return True
    return (user_doc.get("email") or "").strip().lower() in settings.ADMIN_EMAILS


def find_user(user_id: str) -> dict | None:
    try:
        return users_col().find_one({"_id": ObjectId(user_id)})
    except (InvalidId, TypeError):
        return None


# ── Tokens ───────────────────────────────────────────────────────────────────

def _encode(user_id: str, token_type: str, lifetime) -> tuple[str, datetime]:
    now = datetime.now(timezone.utc)
    expires_at = now + lifetime
    payload = {"user_id": user_id, "type": token_type, "iat": now, "exp": expires_at, "jti": uuid.uuid4().hex}
    return jwt.encode(payload, settings.JWT_SECRET_KEY, algorithm="HS256"), expires_at


def create_access_token(user_id: str) -> str:
    token, _ = _encode(user_id, "access", settings.JWT_ACCESS_LIFETIME)
    return token


def create_refresh_token(user_id: str) -> str:
    token, expires_at = _encode(user_id, "refresh", settings.JWT_REFRESH_LIFETIME)
    refresh_tokens_col().insert_one({"token": token, "user_id": user_id, "expires_at": expires_at})
    return token


def issue_tokens(user_id: str) -> dict:
    return {
        "access_token": create_access_token(user_id),
        "refresh_token": create_refresh_token(user_id),
    }


def decode_token(token: str, expected_type: str) -> dict:
    """Decode and validate a token. Raises jwt.InvalidTokenError on any problem."""
    payload = jwt.decode(token, settings.JWT_SECRET_KEY, algorithms=["HS256"])
    if payload.get("type") != expected_type or not payload.get("user_id"):
        raise jwt.InvalidTokenError("Invalid token type")
    return payload


def rotate_refresh_token(token: str) -> str | None:
    """Consume a refresh token and return its user_id, or None if it is invalid or already used."""
    try:
        payload = decode_token(token, "refresh")
    except jwt.InvalidTokenError:
        return None
    deleted = refresh_tokens_col().delete_one({"token": token})
    return payload["user_id"] if deleted.deleted_count else None


def revoke_refresh_token(token: str) -> None:
    refresh_tokens_col().delete_one({"token": token})


# ── Decorators ───────────────────────────────────────────────────────────────

def _authenticate(request) -> tuple[dict | None, object | None]:
    """Return (user_doc, None) on success or (None, error_response) on failure."""
    header = request.headers.get("Authorization", "")
    if not header.startswith("Bearer "):
        return None, error_response("Authorization header missing or malformed", status.HTTP_401_UNAUTHORIZED)
    try:
        payload = decode_token(header.split(" ", 1)[1], "access")
    except jwt.ExpiredSignatureError:
        return None, error_response("Token expired", status.HTTP_401_UNAUTHORIZED)
    except jwt.InvalidTokenError:
        return None, error_response("Invalid token", status.HTTP_401_UNAUTHORIZED)

    user = find_user(payload["user_id"])
    if not user:
        return None, error_response("User not found", status.HTTP_401_UNAUTHORIZED)
    if user.get("disabled"):
        return None, error_response("Account disabled", status.HTTP_403_FORBIDDEN)
    return user, None


_METHODS_WITH_BODY = ("POST", "PUT", "PATCH", "DELETE")


def _check_body_is_readable(request) -> None:
    """Have DRF parse the body even when the handler ignores it.

    Otherwise an endpoint that takes no input would answer "success" to a request
    carrying malformed JSON or an unsupported content type. Parsing here raises
    ParseError (400) or UnsupportedMediaType (415), handled like any other error.

    An absent body stays acceptable: clients legitimately POST with no content.
    """
    if request.method in _METHODS_WITH_BODY and request.body:
        request.data


def jwt_required(view_func):
    @wraps(view_func)
    def wrapper(request, *args, **kwargs):
        user, failure = _authenticate(request)
        if failure:
            return failure
        _check_body_is_readable(request)
        request.user_id = str(user["_id"])
        return view_func(request, *args, **kwargs)

    return wrapper


def admin_required(view_func):
    @wraps(view_func)
    def wrapper(request, *args, **kwargs):
        user, failure = _authenticate(request)
        if failure:
            return failure
        if not user_is_admin(user):
            return error_response("Admin access required", status.HTTP_403_FORBIDDEN)
        _check_body_is_readable(request)
        request.user_id = str(user["_id"])
        return view_func(request, *args, **kwargs)

    return wrapper
