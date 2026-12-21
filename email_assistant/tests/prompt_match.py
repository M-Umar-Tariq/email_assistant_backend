"""Stable identifiers for production LLM system prompts in tests.

Each marker is a substring of the corresponding constant in ``api.prompts``.
If prompts are rewritten, update markers here and run ``test_prompt_markers``.
"""

from __future__ import annotations

from enum import Enum

from api import prompts as production_prompts

# Substrings that must stay present in the mapped production prompt text.
ROUTER = "intent router and retrieval planner"
MAILBOX = "assistant with access to the user's mailbox"
GENERAL = "helpful assistant inside an email productivity app"
OFF_TOPIC = "focused on email and related productivity tasks"
EMAIL_QNA = "email currently being viewed"
EMAIL_IMAGES = "email's images are attached"
INSTANT_REPLIES = "expert at writing short, context-aware email replies"
THREAD_SUMMARY = "expert email conversation summarizer"
LABEL_BATCH = "classify emails using the user's custom label rules"
PRIORITY_BATCH = "intelligent email priority classifier"
MEETING_BATCH = "extract concretely scheduled meetings"
PROFILE_SYSTEM = "analyze email communication patterns"
DRAFT = "expert at writing natural, effective emails"
REWRITE = "You are a professional email editor"
BRIEFING = "daily briefing assistant"
REPLY_DRAFT = "professional email reply writer"

# Maps markers to the prompt constant name (for anchor tests).
MARKER_TO_PROMPT_ATTR: dict[str, str] = {
    ROUTER: "RETRIEVAL_AGENT_PROMPT",
    MAILBOX: "MAILBOX_SYSTEM_PROMPT",
    GENERAL: "GENERAL_PROMPT",
    OFF_TOPIC: "OFF_TOPIC_PROMPT",
    EMAIL_QNA: "ASK_ABOUT_EMAIL_PROMPT",
    EMAIL_IMAGES: "IMAGES_ATTACHED_NOTE",
    INSTANT_REPLIES: "INSTANT_REPLIES_PROMPT",
    THREAD_SUMMARY: "THREAD_SUMMARY_PROMPT",
    LABEL_BATCH: "LABEL_BATCH_PROMPT",
    PRIORITY_BATCH: "PRIORITY_BATCH_PROMPT",
    MEETING_BATCH: "MEETING_EXTRACTION_PROMPT",
    PROFILE_SYSTEM: "PROFILE_SYSTEM_PROMPT",
    DRAFT: "DRAFT_PROMPT",
    REWRITE: "REWRITE_PROMPT",
    BRIEFING: "BRIEFING_PROMPT",
    REPLY_DRAFT: "REPLY_DRAFT_PROMPT",
}


class PromptRole(str, Enum):
    ROUTER = "router"
    MAILBOX = "mailbox"
    GENERAL = "general"
    OFF_TOPIC = "off_topic"
    EMAIL_QNA = "email_qna"
    INSTANT_REPLIES = "instant_replies"
    THREAD_SUMMARY = "thread_summary"
    LABEL_BATCH = "label_batch"
    PRIORITY_BATCH = "priority_batch"
    MEETING_BATCH = "meeting_batch"
    PROFILE = "profile"
    BRIEFING = "briefing"
    DRAFT = "draft"
    REWRITE = "rewrite"
    REPLY_DRAFT = "reply_draft"
    UNKNOWN = "unknown"


def _has(system: str, marker: str) -> bool:
    return marker in system


def detect_role(system: str) -> PromptRole:
    """Classify a system prompt for default fake LLM behaviour."""
    if not system.strip():
        return PromptRole.UNKNOWN
    if _has(system, ROUTER):
        return PromptRole.ROUTER
    if _has(system, MAILBOX):
        return PromptRole.MAILBOX
    if _has(system, OFF_TOPIC):
        return PromptRole.OFF_TOPIC
    if _has(system, GENERAL):
        return PromptRole.GENERAL
    if _has(system, EMAIL_QNA):
        return PromptRole.EMAIL_QNA
    if _has(system, INSTANT_REPLIES):
        return PromptRole.INSTANT_REPLIES
    if _has(system, THREAD_SUMMARY):
        return PromptRole.THREAD_SUMMARY
    if _has(system, LABEL_BATCH):
        return PromptRole.LABEL_BATCH
    if _has(system, PRIORITY_BATCH):
        return PromptRole.PRIORITY_BATCH
    if _has(system, MEETING_BATCH):
        return PromptRole.MEETING_BATCH
    if _has(system, PROFILE_SYSTEM):
        return PromptRole.PROFILE
    if _has(system, BRIEFING):
        return PromptRole.BRIEFING
    if _has(system, DRAFT):
        return PromptRole.DRAFT
    if _has(system, REWRITE):
        return PromptRole.REWRITE
    if _has(system, REPLY_DRAFT):
        return PromptRole.REPLY_DRAFT
    return PromptRole.UNKNOWN


def assert_markers_anchored() -> list[str]:
    """Return human-readable errors if any marker is missing from its prompt."""
    errors: list[str] = []
    for marker, attr in MARKER_TO_PROMPT_ATTR.items():
        text = getattr(production_prompts, attr, None)
        if not isinstance(text, str):
            errors.append(f"api.prompts.{attr} is missing or not a string")
            continue
        if marker not in text:
            errors.append(
                f"Marker {marker!r} not found in api.prompts.{attr}; "
                "update tests/prompt_match.py after prompt edits",
            )
    return errors