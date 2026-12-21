"""Learned agent profile entity model."""

from datetime import datetime, timezone
from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field
from database.models.base import BaseEntity


class ProfileCommunicationStyle(BaseModel):
    tone: str = "Not enough data yet"
    formality: str = "unknown"
    avg_length: str = "unknown"
    greeting_pattern: str = ""
    sign_off_pattern: str = ""


class KeyContact(BaseModel):
    name: str = ""
    email: str = ""
    relationship: str = "colleague"
    interaction_frequency: str = "weekly"
    primary_topics: List[str] = Field(default_factory=list)


class ProfileWorkPatterns(BaseModel):
    peak_hours: str = "Not enough data"
    communication_style: str = "Not enough data"
    priorities: str = "Not enough data"


class ProfileResponsePreferences(BaseModel):
    urgency_handling: str = "Not enough data"
    delegation_style: str = "Not enough data"


class AgentProfileScope(BaseModel):
    communication_style: ProfileCommunicationStyle = Field(default_factory=ProfileCommunicationStyle)
    key_contacts: List[KeyContact] = Field(default_factory=list)
    topics_and_interests: List[str] = Field(default_factory=list)
    work_patterns: ProfileWorkPatterns = Field(default_factory=ProfileWorkPatterns)
    personality_traits: List[str] = Field(default_factory=list)
    response_preferences: ProfileResponsePreferences = Field(default_factory=ProfileResponsePreferences)
    email_count_analyzed: int = 0
    built_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    expires_at: Optional[datetime] = None


class AgentProfile(BaseEntity):
    id: Optional[str] = Field(default=None, alias="_id")
    user_id: str
    scopes: Dict[str, AgentProfileScope] = Field(default_factory=dict)

