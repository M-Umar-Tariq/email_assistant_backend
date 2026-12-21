"""User preferences and settings entity model."""

from datetime import datetime, timezone
from typing import Any, List, Optional
from pydantic import Field
from database.models.base import BaseEntity


class LabelRule(BaseEntity):
    name: str
    instruction: str = ""
    color: str = "#3b82f6"


class UserSettings(BaseEntity):
    id: Optional[str] = Field(default=None, alias="_id")
    user_id: str
    daily_briefing: bool = True
    slack_digest: bool = False
    critical_alerts: bool = True
    ai_suggestions: bool = True
    auto_labeling: bool = True
    thread_summaries: bool = True
    sync_range_months: int = 12
    auto_sync_minutes: int = 15
    occupation: str = ""
    important_emails_notes: str = ""
    draft_style_notes: str = ""
    ai_label_rules: List[dict] = Field(default_factory=list)
    onboarding_completed: bool = False
    updated_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))

