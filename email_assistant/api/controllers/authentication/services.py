
"""Services for user authentication and account management."""

import logging
import secrets
from datetime import datetime, timedelta, timezone

from django.conf import settings
from django.contrib.auth.hashers import (
    check_password,
    make_password,
)

from api.controllers.authentication import dal
from api.controllers.authentication.password_reset_email import build_password_reset_bodies
from api.controllers.authentication.transactional_mailer import (
    EmailDeliveryError,
    send_system_email,
)
from api.controllers.settings.services import create_default_settings
from api.controllers.authentication.jwt import user_is_admin

logger = logging.getLogger(__name__)

RESET_CODE_TTL = timedelta(minutes=15)


# --------------------------------------------------
# Custom Authentication Exception
# --------------------------------------------------

class AuthError(Exception):
    pass


class EmailAlreadyExists(AuthError):
    pass


class EmailDeliveryFailed(AuthError):
    pass


class InvalidResetCode(AuthError):
    pass


# --------------------------------------------------
# Register New User
# --------------------------------------------------

def create_user(
    email: str,
    password: str,
    name: str = "",
    first_name: str = "",
    last_name: str = "",
) -> dict:

    # Normalize email address
    email = email.strip().lower()

    # Check whether email already exists
    existing_user = dal.find_by_email(email)

    if existing_user:
        raise EmailAlreadyExists(
            "A user with this email already exists"
        )

    # Clean name fields
    first_name = first_name.strip()
    last_name = last_name.strip()

    # Generate full name
    computed_name = f"{first_name} {last_name}".strip()

    if computed_name:
        name = computed_name
    else:
        name = name.strip()

    # Get current UTC time
    now = datetime.now(timezone.utc)

    # Prepare user data
    user_data = {
        "email": email,
        "password_hash": make_password(password),
        "name": name,
        "first_name": first_name,
        "last_name": last_name,
        "timezone": "UTC",
        "disabled": False,
        "created_at": now,
        "updated_at": now,
    }

    # Save user in database
    try:
        user_id = dal.insert_user(user_data)
        user_data["_id"] = user_id

    except dal.DuplicateKeyError:
        raise AuthError(
            "A user with this email already exists"
        )

    # Create default user settings
    create_default_settings(
        str(user_data["_id"])
    )

    # Return formatted user information
    return serialize_user(user_data)


# --------------------------------------------------
# Authenticate User (Login)
# --------------------------------------------------

def authenticate(
    email: str,
    password: str,
) -> dict:

    # Normalize email
    email = email.strip().lower()

    # Find user by email
    user = dal.find_by_email(email)

    # Validate email and password
    if not user:
        raise AuthError(
            "Invalid email or password"
        )

    password_valid = check_password(
        password,
        user.get("password_hash", ""),
    )

    if not password_valid:
        raise AuthError(
            "Invalid email or password"
        )

    # Check whether account is disabled
    if user.get("disabled"):
        raise AuthError(
            "Account disabled"
        )

    # Return user information
    return serialize_user(user)


# --------------------------------------------------
# Forgot password — send a verification code
# --------------------------------------------------

def request_password_reset(email: str) -> dict:
    email = email.strip().lower()
    user = dal.find_by_email(email)

    if not user:
        raise AuthError("No account found with this email address")

    if user.get("disabled"):
        raise AuthError("Account disabled")

    plain_code = f"{secrets.randbelow(1_000_000):06d}"
    expires_at = datetime.now(timezone.utc) + RESET_CODE_TTL
    dal.save_reset_code(email, make_password(plain_code), expires_at)

    display_name = user.get("name") or user.get("first_name") or ""
    text_body, html_body = build_password_reset_bodies(
        code=plain_code,
        recipient_name=display_name,
    )

    try:
        send_system_email(
            to=email,
            subject="Your Smart Mail AI password reset code",
            text_body=text_body,
            html_body=html_body,
        )
    except EmailDeliveryError as exc:
        if settings.DEBUG:
            logger.warning("Password reset code for %s: %s", email, plain_code)
            return {"message": "Verification code sent to your email"}
        dal.delete_reset_code(email)
        raise EmailDeliveryFailed(str(exc)) from exc

    return {"message": "Verification code sent to your email"}


# --------------------------------------------------
# Reset User Password (with verification code)
# --------------------------------------------------

def reset_password(
    email: str,
    code: str,
    new_password: str,
) -> dict:
    email = email.strip().lower()
    code = code.strip()

    user = dal.find_by_email(email)
    if not user:
        raise AuthError("No account found with this email address")

    if user.get("disabled"):
        raise AuthError("Account disabled")

    record = dal.find_reset_code(email)
    if not record:
        raise InvalidResetCode("No reset code found. Request a new one.")

    expires_at = record.get("expires_at")
    if expires_at and expires_at < datetime.now(timezone.utc):
        dal.delete_reset_code(email)
        raise InvalidResetCode("This code has expired. Request a new one.")

    if not check_password(code, record.get("code_hash", "")):
        raise InvalidResetCode("Invalid verification code")

    password_hash = make_password(new_password)
    dal.update_password(user["_id"], password_hash)
    dal.delete_reset_code(email)

    return {"message": "Password updated successfully"}


# --------------------------------------------------
# Get User Information
# --------------------------------------------------

def get_user(user_id: str) -> dict | None:

    # Find user by ID
    user = dal.find_by_id(user_id)

    if not user:
        return None

    # Return formatted user
    return serialize_user(user)


# --------------------------------------------------
# Update User Profile
# --------------------------------------------------

def update_user(
    user_id: str,
    data: dict,
) -> dict | None:

    # Update user information
    dal.update_user_by_id(
        user_id,
        data,
    )

    # Retrieve updated user
    updated_user = get_user(user_id)

    return updated_user


# --------------------------------------------------
# Format User Information
# --------------------------------------------------

def serialize_user(doc: dict) -> dict:
    """Convert a database user document into an API response."""

    return {
        "id": str(doc["_id"]),
        "email": doc["email"],
        "name": doc.get("name", ""),
        "first_name": doc.get("first_name", ""),
        "last_name": doc.get("last_name", ""),
        "timezone": doc.get("timezone", "UTC"),
        "created_at": doc.get("created_at"),
        "is_admin": user_is_admin(doc),
        "disabled": bool(doc.get("disabled")),
    }
