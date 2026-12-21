"""Meeting and calendar event entity model."""

from datetime import datetime, timezone
from typing import List, Optional
from pydantic import Field
from database.models.base import BaseEntity


class Meeting(BaseEntity):
    id: Optional[str] = Field(default=None, alias="_id")
    user_id: str
    title: str = "Meeting"
    start: datetime
    end: datetime
    location: Optional[str] = None
    meeting_link: Optional[str] = None
    attendees: List[str] = Field(default_factory=list)
    notes: str = ""
    source: str = "manual"
    email_id: Optional[str] = None
    mailbox_id: Optional[str] = None
    conflict: bool = False
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))

