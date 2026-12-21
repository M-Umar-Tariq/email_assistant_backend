"""Email entities models: metadata, body, attachment, and deleted tombstone."""

from datetime import datetime, timezone
from typing import Any, List, Optional
from pydantic import BaseModel, Field
from database.models.base import BaseEntity


class EmailParticipant(BaseModel):
    name: str = ""
    email: str = ""


class ThreadReply(BaseModel):
    message_id: Optional[str] = None
    from_name: str = ""
    from_email: str = ""
    date: Optional[str] = None
    body: str = ""
    body_html: Optional[str] = None


class SentReply(BaseModel):
    message_id: str
    body: str
    subject: str = ""
    to: List[str] = Field(default_factory=list)
    cc: List[str] = Field(default_factory=list)
    from_email: str
    date: str


class EmailMetadata(BaseEntity):
    id: Optional[str] = Field(default=None, alias="_id")
    user_id: str
    mailbox_id: str
    imap_uid: Optional[int] = None
    message_id: Optional[str] = None
    thread_id: Optional[str] = None
    subject: str = ""
    from_name: str = ""
    from_email: str = ""
    to: List[EmailParticipant] = Field(default_factory=list)
    cc: List[EmailParticipant] = Field(default_factory=list)
    date: Optional[datetime] = None
    original_date: Optional[datetime] = None
    preview: str = ""
    body_text: str = ""
    has_attachment: bool = False
    attachments: List[dict] = Field(default_factory=list)
    attachment_text: str = ""
    read: bool = False
    starred: bool = False
    replied_at: Optional[str] = None
    reply_count: int = 0
    labels: List[str] = Field(default_factory=list)
    priority: str = "medium"
    snoozed_until: Optional[datetime] = None
    state: str = "inbox"
    previous_state: Optional[str] = None
    thread_replies: List[ThreadReply] = Field(default_factory=list)
    sent_replies: List[SentReply] = Field(default_factory=list)
    thread_message_ids: List[str] = Field(default_factory=list)
    thread_uids: List[int] = Field(default_factory=list)
    ai_summary: Optional[str] = None
    thread_summary_at: Optional[datetime] = None
    thread_summary_reply_count: Optional[int] = None
    detected_meeting: Optional[dict] = None
    meeting_status: Optional[str] = None
    meeting_id: Optional[str] = None
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


class EmailBody(BaseEntity):
    id: Optional[str] = Field(default=None, alias="_id")
    user_id: str
    mailbox_id: str
    email_id: str
    message_id: str
    body_html: str = ""


class EmailAttachment(BaseEntity):
    id: Optional[str] = Field(default=None, alias="_id")
    user_id: str
    mailbox_id: str
    email_id: str
    index: int
    filename: str
    content_type: str = "application/octet-stream"
    size: int = 0
    data_b64: str = ""
    text_content: Optional[str] = None


class DeletedMessage(BaseEntity):
    id: Optional[str] = Field(default=None, alias="_id")
    user_id: str
    mailbox_id: str
    message_id: str
    imap_uid: Optional[int] = None
    deleted_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))

