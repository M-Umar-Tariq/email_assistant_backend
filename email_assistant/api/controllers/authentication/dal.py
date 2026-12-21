"""Data access layer for user authentication and accounts."""

import re
from datetime import datetime, timezone

from bson import ObjectId
from pymongo.errors import DuplicateKeyError

from api.controllers.authentication.jwt import find_user
from database.db import password_reset_codes_col, users_col

__all__ = [
    "DuplicateKeyError",
    "find_by_email",
    "find_by_id",
    "insert_user",
    "delete_reset_code",
    "find_reset_code",
    "save_reset_code",
    "update_password",
    "update_user_by_id",
]


def find_by_email(email: str) -> dict | None:
    user = users_col().find_one({"email": email})
    if user:
        return user
    # Accounts created before emails were normalised may use mixed case.
    return users_col().find_one({"email": {"$regex": f"^{re.escape(email)}$", "$options": "i"}})


def find_by_id(user_id: str) -> dict | None:
    return find_user(user_id)


def insert_user(doc: dict):
    return users_col().insert_one(doc).inserted_id


def update_password(user_oid, password_hash: str) -> None:
    users_col().update_one(
        {"_id": user_oid},
        {
            "$set": {
                "password_hash": password_hash,
                "updated_at": datetime.now(timezone.utc),
            }
        },
    )


def save_reset_code(email: str, code_hash: str, expires_at: datetime) -> None:
    password_reset_codes_col().replace_one(
        {"email": email},
        {
            "email": email,
            "code_hash": code_hash,
            "expires_at": expires_at,
            "created_at": datetime.now(timezone.utc),
        },
        upsert=True,
    )


def find_reset_code(email: str) -> dict | None:
    return password_reset_codes_col().find_one({"email": email})


def delete_reset_code(email: str) -> None:
    password_reset_codes_col().delete_many({"email": email})


def update_user_by_id(user_id: str, data: dict) -> None:
    users_col().update_one(
        {"_id": ObjectId(user_id)},
        {"$set": {**data, "updated_at": datetime.now(timezone.utc)}},
    )

