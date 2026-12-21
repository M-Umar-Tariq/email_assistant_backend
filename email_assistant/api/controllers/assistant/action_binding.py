"""Bind assistant actions to the retrieval plan and fetched emails.

Summaries only need emails in the LLM context; executors (mark read, archive, …)
resolve targets again from the action payload. When the model omits filters or
IDs, execution used to find nothing even though retrieval already had the right mail.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone

from api.controllers.mail.sender_match import sender_brand_tokens
from typing import Any

# Actions that resolve targets via `target_ids()` (not whole-inbox or compose).
FILTER_TARGETED_TYPES = frozenset({
    "mark_read",
    "mark_unread",
    "star_email",
    "unstar_email",
    "set_priority",
    "add_label",
    "remove_label",
    "trash_email",
    "delete_email",
    "move_to_trash",
    "permanent_delete_email",
    "archive_email",
    "move_to_spam",
    "restore_to_inbox",
    "snooze_email",
    "unsnooze_email",
})

# Never attach fetched IDs — these intentionally ignore the retrieval slice.
WHOLE_INBOX_TYPES = frozenset({
    "mark_all_read",
    "mark_all_unread",
    "mark_all_starred",
    "mark_all_unstarred",
    "archive_all_read",
    "empty_trash",
})

_EXPLICIT_TARGET_KEYS = (
    "email_id",
    "email_ids",
    "from_email",
    "subject",
    "keywords",
)

_FILTER_KEYS_FROM_PLAN = (
    ("folder", "folder"),
    ("date_from", "date_from"),
    ("date_to", "date_to"),
)

# Read/star flags in the retrieval plan describe which emails to load, not
# which emails to mutate (mark-read should not skip already-read messages).
_STATUS_AGNOSTIC_TYPES = frozenset({
    "mark_read",
    "mark_unread",
    "star_email",
    "unstar_email",
})

# Status filters on the action can contradict the retrieved set once IDs are bound.
_CONFLICTING_FILTER_KEYS = (
    "read",
    "starred",
    "keywords",
    "from_email",
    "subject",
    "limit",
)


@dataclass(frozen=True)
class RetrievalContext:
    """Emails and filters already chosen for this user turn."""

    plan: dict[str, Any]
    email_ids: list[str]
    mailbox_id: str | None = None


def _has_explicit_target(action: dict) -> bool:
    if action.get("email_id"):
        return True
    ids = action.get("email_ids")
    if isinstance(ids, list) and any(str(i).strip() for i in ids):
        return True
    for key in ("from_email", "subject", "keywords"):
        if str(action.get(key) or "").strip():
            return True
    return False


def _iso_datetime(value: Any) -> str | None:
    if isinstance(value, datetime):
        return value.isoformat()
    if value is None:
        return None
    text = str(value).strip()
    return text or None


def _merge_plan_filters(action: dict, plan: dict) -> None:
    """Copy retrieval plan constraints onto the action when fields are missing."""
    for action_key, plan_key in _FILTER_KEYS_FROM_PLAN:
        if action.get(action_key):
            continue
        raw = plan.get(plan_key)
        if plan_key in ("date_from", "date_to"):
            iso = _iso_datetime(raw)
            if iso:
                action[action_key] = iso
        elif raw:
            action[action_key] = raw

    atype = action.get("type", "")
    if atype not in _STATUS_AGNOSTIC_TYPES:
        if plan.get("unread") is True and action.get("read") is None:
            action["read"] = False
        elif plan.get("unread") is False and action.get("read") is None:
            action["read"] = True


def _retrieval_sender_scope(plan: dict) -> bool:
    if plan.get("senders"):
        return True
    return bool(str(plan.get("search_query") or "").strip())


def _replace_address_with_sender_tokens(action: dict, plan: dict) -> None:
    tokens = [str(value).strip().lower() for value in (plan.get("senders") or []) if str(value).strip()]
    if not tokens:
        address = str(action.get("from_email") or "").strip()
        if address and "@" in address:
            tokens = sender_brand_tokens(address)
        elif address:
            tokens = [address.lower()]
    if not tokens:
        return
    action["senders"] = tokens
    action.pop("from_email", None)


def _narrow_sender_guess(action: dict, context: RetrievalContext) -> bool:
    """True when the model picked one address but retrieval scoped a broader sender."""
    if not context.email_ids or not _retrieval_sender_scope(context.plan):
        return False
    if str(action.get("email_id") or "").strip():
        return False
    ids = action.get("email_ids")
    if isinstance(ids, list) and ids:
        return False
    return bool(str(action.get("from_email") or "").strip())


def _attach_retrieved_ids(action: dict, email_ids: list[str]) -> None:
    unique = list(dict.fromkeys(email_ids))
    action["email_ids"] = unique
    for key in _CONFLICTING_FILTER_KEYS:
        action.pop(key, None)


def bind_action_to_retrieval(action: dict, context: RetrievalContext) -> dict:
    """Return a copy of the action aligned with what retrieval already fetched."""
    bound = dict(action)
    atype = bound.get("type", "")

    if atype not in FILTER_TARGETED_TYPES or atype in WHOLE_INBOX_TYPES:
        return bound

    if context.mailbox_id and not bound.get("mailbox_id"):
        bound["mailbox_id"] = context.mailbox_id

    if atype == "mark_read" and not _has_explicit_target(bound):
        bound.pop("read", None)

    if context.plan.get("period_label"):
        bound["period_label"] = context.plan["period_label"]

    if context.plan.get("senders"):
        bound["senders"] = list(context.plan["senders"])

    if atype == "restore_to_inbox":
        folder = context.plan.get("folder") or bound.get("folder")
        if folder and folder != "inbox":
            bound["folder"] = folder
        elif not bound.get("folder") or bound.get("folder") == "inbox":
            bound["folder"] = "trash"

    if _has_explicit_target(bound):
        if _narrow_sender_guess(bound, context):
            _attach_retrieved_ids(bound, context.email_ids)
            _merge_plan_filters(bound, context.plan)
            return bound
        if _retrieval_sender_scope(context.plan) and str(bound.get("from_email") or "").strip():
            _replace_address_with_sender_tokens(bound, context.plan)
            if context.email_ids:
                _attach_retrieved_ids(bound, context.email_ids)
            _merge_plan_filters(bound, context.plan)
            return bound
        _merge_plan_filters(bound, context.plan)
        return bound

    if context.email_ids:
        _attach_retrieved_ids(bound, context.email_ids)
        _merge_plan_filters(bound, context.plan)
        return bound

    _merge_plan_filters(bound, context.plan)
    return bound


def _plan_from_action(action: dict) -> dict:
    """Rebuild a retrieval-shaped plan from fields stored on an action."""
    date_from = action.get("date_from")
    date_to = action.get("date_to")
    if isinstance(date_from, str):
        date_from = _parse_iso(date_from)
    if isinstance(date_to, str):
        date_to = _parse_iso(date_to)
    senders = action.get("senders")
    if not isinstance(senders, list):
        senders = []
    if not senders:
        token = str(action.get("from_email") or "").strip()
        if token:
            if "@" in token:
                senders = sender_brand_tokens(token)
            else:
                senders = [token.lower()]
    folder = action.get("folder") or "inbox"
    if action.get("type") == "restore_to_inbox" and folder == "inbox":
        folder = "trash"
    return {
        "folder": folder,
        "period_label": action.get("period_label"),
        "date_from": date_from,
        "date_to": date_to,
        "senders": senders,
        "unread": None,
        "bulk_action": False,
        "limit": 0,
        "fetch_all": True,
    }


def _parse_iso(value: str) -> datetime | None:
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except (TypeError, ValueError):
        return None
    if parsed.tzinfo is None:
        return parsed.replace(tzinfo=timezone.utc)
    return parsed


def enrich_action_for_execute(user_id: str, action: dict) -> dict:
    """Re-attach retrieval targets when the client retries a scoped action."""
    action = dict(action)
    if action.get("type") not in FILTER_TARGETED_TYPES:
        return action
    if str(action.get("email_id") or "").strip():
        return action
    ids = action.get("email_ids")
    if isinstance(ids, list) and any(str(value).strip() for value in ids):
        return action

    address = str(action.get("from_email") or "").strip()
    if address and not action.get("senders"):
        if "@" in address:
            tokens = sender_brand_tokens(address)
            if tokens:
                action["senders"] = tokens
                action.pop("from_email", None)
        else:
            action["senders"] = [address.lower()]
            action.pop("from_email", None)

    plan = _plan_from_action(action)
    has_scope = bool(
        plan.get("senders")
        or plan.get("period_label")
        or plan.get("date_from")
        or str(action.get("keywords") or "").strip()
        or str(action.get("from_email") or "").strip()
    )
    if not has_scope:
        return action

    from api.controllers.assistant import dal as assistant_dal

    docs = assistant_dal.find_recent_emails(
        user_id,
        action.get("mailbox_id"),
        plan,
    )
    return bind_actions_to_retrieval(
        [action],
        docs,
        plan,
        action.get("mailbox_id"),
    )[0]


def bind_actions_to_retrieval(
    actions: list[dict],
    docs: list[dict],
    plan: dict,
    mailbox_id: str | None = None,
) -> list[dict]:
    """Align every proposed action with the retrieval plan and document set."""
    if plan.get("bulk_action"):
        return [dict(action) for action in actions]

    email_ids = [
        str(doc["_id"])
        for doc in docs
        if isinstance(doc, dict) and doc.get("_id")
    ]
    context = RetrievalContext(
        plan=plan,
        email_ids=email_ids,
        mailbox_id=mailbox_id,
    )
    return [
        bind_action_to_retrieval(action, context)
        for action in actions
    ]