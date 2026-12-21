"""Mailbox entity model."""

from datetime import datetime, timezone
from typing import Optional
from pydantic import Field
from database.models.base import BaseEntity


class Mailbox(BaseEntity):
    id: Optional[str] = Field(default=None, alias="_id")
    user_id: str
    name: str = ""
    email: str
    color: str = "#0ea5e9"
    provider: str = "imap"
    auth_type: str = "password"
    imap_host: str = ""
    imap_port: int = 993
    imap_secure: bool = True
    smtp_host: str = ""
    smtp_port: int = 587
    smtp_secure: bool = True
    username: str = ""
    encrypted_password: str = ""
    sync_status: str = "pending"
    sync_started_at: Optional[datetime] = None
    last_sync_at: Optional[datetime] = None
    last_sync_error: Optional[str] = None
    sync_total_fetched: int = 0
    sync_processed: int = 0
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    updated_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))

