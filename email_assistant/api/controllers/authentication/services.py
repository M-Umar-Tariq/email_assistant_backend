import re
from datetime import datetime, timezone

from bson import ObjectId
from django.contrib.auth.hashers import check_password, make_password
from pymongo.errors import DuplicateKeyError

from api.authentication import find_user, user_is_admin
from api.controllers.settings.services import create_default_settings
from database.db import users_col


class AuthError(Exception):
    pass


def _find_by_email(email: str) -> dict | None:
    user = users_col().find_one({"email": email})
    if user:
        return user
    # Accounts created before emails were normalised may use mixed case.
    return users_col().find_one({"email": {"$regex": f"^{re.escape(email)}$", "$options": "i"}})


def create_user(email: str, password: str, name: str) -> dict:
    email = email.strip().lower()
    if _find_by_email(email):
        raise AuthError("A user with this email already exists")

    now = datetime.now(timezone.utc)
    doc = {
        "email": email,
        "password_hash": make_password(password),
        "name": name.strip(),
        "timezone": "UTC",
        "disabled": False,
        "created_at": now,
        "updated_at": now,
    }
    try:
        doc["_id"] = users_col().insert_one(doc).inserted_id
    except DuplicateKeyError:
        raise AuthError("A user with this email already exists")
    create_default_settings(str(doc["_id"]))
    return serialize_user(doc)


def authenticate(email: str, password: str) -> dict:
    user = _find_by_email(email.strip().lower())
    if not user or not check_password(password, user.get("password_hash", "")):
        raise AuthError("Invalid email or password")
    if user.get("disabled"):
        raise AuthError("Account disabled")
    return serialize_user(user)


def get_user(user_id: str) -> dict | None:
    user = find_user(user_id)
    return serialize_user(user) if user else None


def update_user(user_id: str, data: dict) -> dict | None:
    users_col().update_one(
        {"_id": ObjectId(user_id)},
        {"$set": {**data, "updated_at": datetime.now(timezone.utc)}},
    )
    return get_user(user_id)


def serialize_user(doc: dict) -> dict:
    return {
        "id": str(doc["_id"]),
        "email": doc["email"],
        "name": doc.get("name", ""),
        "timezone": doc.get("timezone", "UTC"),
        "created_at": doc.get("created_at"),
        "is_admin": user_is_admin(doc),
        "disabled": bool(doc.get("disabled")),
    }
