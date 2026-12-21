"""User entity model."""

from datetime import datetime, timezone
from typing import Optional
from pydantic import Field
from database.models.base import BaseEntity


class User(BaseEntity):
    id: Optional[str] = Field(default=None, alias="_id")
    email: str
    password_hash: str
    name: str = ""
    first_name: str = ""
    last_name: str = ""
    timezone: str = "UTC"
    disabled: bool = False
    is_admin: bool = False
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    updated_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


class RefreshToken(BaseEntity):
    id: Optional[str] = Field(default=None, alias="_id")
    token: str
    user_id: str
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    expires_at: datetime

