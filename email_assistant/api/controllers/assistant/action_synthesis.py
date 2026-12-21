"""Infer executable actions when the model replies in prose but omits tools."""

from __future__ import annotations

import re

from api.controllers.assistant.actions import ACTION_TYPES


def _looks_like_question_only(message: str) -> bool:
    text = message.strip()
    if not text.endswith("?"):
        return False
    return not re.search(
        r"\b(trash|delete|archive|mark|star|snooze|send|reply|forward|move)\b",
        text,
        re.I,
    )


def infer_command_action(message: str) -> str | None:
    """Map clear imperatives in the user message to a supported action type."""
    if _looks_like_question_only(message):
        return None

    lower = message.lower()

    if re.search(r"\b(permanently delete|delete permanently|delete forever)\b", lower):
        return "permanent_delete_email"
    if re.search(r"\b(untrash|undelete)\b", lower):
        return "restore_to_inbox"
    if re.search(r"\brestore\b", lower) and re.search(
        r"\b(trash|bin|inbox|all)\b",
        lower,
    ):
        return "restore_to_inbox"
    if re.search(r"\b(empty trash|empty bin)\b", lower):
        return "empty_trash"
    if re.search(r"\b(move to spam|report spam|mark as spam)\b", lower):
        return "move_to_spam"
    if re.search(r"\barchive\b", lower):
        return "archive_email"
    if re.search(r"\bmark\b.*\bunread\b", lower):
        return "mark_unread"
    if re.search(r"\bmark\b.*\bread\b", lower) or re.search(r"\bread\b.*\bmark\b", lower):
        return "mark_read"
    if re.search(r"\bunstar\b", lower):
        return "unstar_email"
    if re.search(r"\bstar\b", lower):
        return "star_email"
    if re.search(r"\b(trash|delete)\b", lower):
        return "trash_email"

    return None


def _action_has_scope(plan: dict, docs: list) -> bool:
    if docs:
        return True
    folder = plan.get("folder")
    if folder and folder != "inbox":
        return True
    if plan.get("senders"):
        return True
    if plan.get("period_label") or plan.get("date_from"):
        return True
    if str(plan.get("search_query") or "").strip():
        return True
    return False


def synthesize_draft_action(message: str, plan: dict, docs: list[dict]) -> dict | None:
    """Build a minimal action payload when the LLM forgot to call tools."""
    if plan.get("bulk_action"):
        return None

    action_type = infer_command_action(message)
    if not action_type or action_type not in ACTION_TYPES:
        return None
    if not _action_has_scope(plan, docs):
        return None

    action: dict = {"type": action_type}

    if plan.get("senders"):
        action["senders"] = list(plan["senders"])
    if plan.get("period_label"):
        action["period_label"] = plan["period_label"]
    folder = plan.get("folder")
    if folder:
        action["folder"] = folder
    if action_type == "restore_to_inbox" and action.get("folder", "inbox") == "inbox":
        action["folder"] = "trash"
    if plan.get("search_query") and not plan.get("senders"):
        action["keywords"] = plan["search_query"]

    return action