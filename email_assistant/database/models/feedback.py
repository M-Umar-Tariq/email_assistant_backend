"""Feedback entity model."""

from datetime import datetime, timezone
from typing import Optional
from pydantic import Field
from database.models.base import BaseEntity


class Feedback(BaseEntity):
    id: Optional[str] = Field(default=None, alias="_id")
    user_id: str
    message: str
    category: str = "general"
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))

