"""Executes actions proposed by the assistant after the user approves them."""

import logging
import re
from datetime import datetime, timezone

from api.controllers.inbox import services as inbox
from api.controllers.mailboxes.services import default_mailbox, find_mailbox
from api.controllers.outbox import services as outbox
from api.controllers.search.services import search_emails
from api.controllers.settings.services import get_user_preferences_prompt
from api.emails import store
from api.emails.queries import folder_clauses
from api.utils.llm import chat
from database.db import email_metadata_col

logger = logging.getLogger(__name__)

MAX_RETURNED_IDS = 500


class ActionError(Exception):
    pass


# ── Targeting ────────────────────────────────────────────────────────────────

def _clean_id(value) -> str:
    return str(value or "").strip().strip("`'\" ")


def _existing_ids(user_id: str, ids: list[str]) -> list[str]:
    found = {doc["_id"] for doc in email_metadata_col().find({"_id": {"$in": ids}, "user_id": user_id}, {"_id": 1})}
    return [email_id for email_id in ids if email_id in found]


def _as_bool(value) -> bool | None:
    if isinstance(value, bool):
        return value
    if isinstance(value, str) and value.lower() in ("true", "false"):
        return value.lower() == "true"
    return None


def _parse_datetime(value) -> datetime | None:
    try:
        parsed = datetime.fromisoformat(str(value).replace("Z", "+00:00")) if value else None
    except ValueError:
        return None
    return parsed if parsed is None or parsed.tzinfo else parsed.replace(tzinfo=timezone.utc)


def _filter_clauses(action: dict) -> list[dict]:
    clauses = []
    if action.get("from_email"):
        clauses.append({"from_email": {"$regex": f"^{re.escape(action['from_email'].strip())}$", "$options": "i"}})
    if action.get("subject"):
        clauses.append({"subject": {"$regex": re.escape(action["subject"].strip()), "$options": "i"}})
    for word in str(action.get("keywords") or "").split():
        pattern = {"$regex": re.escape(word), "$options": "i"}
        clauses.append({"$or": [{"subject": pattern}, {"preview": pattern}, {"from_name": pattern}, {"body_text": pattern}]})
    read = _as_bool(action.get("read"))
    if read is None and action.get("unread_only"):
        read = False
    if read is not None:
        clauses.append({"read": read})
    starred = _as_bool(action.get("starred"))
    if starred is not None:
        clauses.append({"starred": starred})
    if action.get("label_name") or action.get("label"):
        clauses.append({"labels": action.get("label_name") or action.get("label")})
    date_from, date_to = _parse_datetime(action.get("date_from")), _parse_datetime(action.get("date_to"))
    if date_from:
        clauses.append({"date": {"$gte": date_from}})
    if date_to:
        clauses.append({"date": {"$lte": date_to}})
    return clauses


def _query_ids(user_id: str, action: dict, extra: list[dict], allow_unfiltered: bool = False) -> list[str]:
    filters = _filter_clauses(action) + extra
    if not filters and not allow_unfiltered:
        return []
    query = {"$and": folder_clauses(user_id, action.get("folder") or "inbox", action.get("mailbox_id")) + filters}
    cursor = email_metadata_col().find(query, {"_id": 1}).sort("date", -1)
    try:
        limit = int(action.get("limit") or 0)
    except (TypeError, ValueError):
        limit = 0
    if limit > 0:
        cursor = cursor.limit(limit)
    return [doc["_id"] for doc in cursor]


def target_ids(user_id: str, action: dict) -> list[str]:
    """Explicit email_ids / email_id first, otherwise the emails matching the action's filters."""
    explicit = [_clean_id(i) for i in action.get("email_ids") or [] if _clean_id(i)]
    if action.get("email_id"):
        explicit.append(_clean_id(action["email_id"]))
    if explicit:
        found = _existing_ids(user_id, list(dict.fromkeys(explicit)))
        if found:
            return found
    return _query_ids(user_id, action, [])


def _single_id(user_id: str, action: dict) -> str:
    ids = target_ids(user_id, action)
    if not ids:
        raise ActionError("No matching email found. Mention the email, its sender or its subject.")
    return ids[0]


def _reply_target(user_id: str, action: dict) -> dict:
    """Replies must target a specific email (by id or exact sender) — never a fuzzy keyword match."""
    if not (action.get("email_id") or action.get("email_ids") or action.get("from_email")):
        raise ActionError("Tell me which email to reply to (or who sent it).")
    email = store.find_email(user_id, _single_id(user_id, action))
    sender = (email.get("from_email") or "").lower()
    claimed = (action.get("from_email") or "").strip().lower()
    if claimed and claimed != sender:
        raise ActionError(f"Safety check: that email is from {sender}, not {claimed}. Nothing was sent.")
    return email


# ── Helpers ──────────────────────────────────────────────────────────────────

def _addresses(value) -> list[str]:
    values = [value] if isinstance(value, str) else value or []
    return [str(v).strip() for v in values if str(v).strip()]


_FENCE = re.compile(r"^```[a-zA-Z]*\s*|\s*```$", re.MULTILINE)
_PREAMBLE = re.compile(
    r"^(?:here(?:'s| is)?|sure|of course|certainly|below is)[^\n]*(?:draft|reply|response|email)[^\n]*\n+",
    re.IGNORECASE,
)


def clean_body(text: str) -> str:
    """Strip LLM scaffolding (code fences, 'Here is the draft:') so recipients never see it."""
    cleaned = _PREAMBLE.sub("", _FENCE.sub("", (text or "").strip()).strip(), count=1).strip()
    if len(cleaned) > 2 and cleaned[0] == cleaned[-1] == '"':
        cleaned = cleaned[1:-1].strip()
    return cleaned


def _draft_reply_text(user_id: str, email: dict, instructions: str) -> str:
    preferences = get_user_preferences_prompt(user_id)
    return clean_body(chat(
        system_prompt=(
            "Draft a reply email matching the formality of the original. Be concise and natural. "
            "Return ONLY the body text." + (f"\n{preferences}" if preferences else "")
        ),
        user_message=(
            f"Original email from {email.get('from_name', '')} <{email.get('from_email', '')}>\n"
            f"Subject: {email.get('subject', '')}\n\n{(email.get('body_text') or '')[:2000]}\n\n"
            f"Instructions: {instructions or 'Write a helpful reply'}"
        ),
        temperature=0.6,
    ))


def _mailbox_id(user_id: str, action: dict, email: dict | None = None) -> str:
    if action.get("mailbox_id"):
        return action["mailbox_id"]
    if email:
        return email["mailbox_id"]
    mailbox = default_mailbox(user_id)
    if not mailbox:
        raise ActionError("Add a mailbox first.")
    return str(mailbox["_id"])


def _send(operation, *args) -> None:
    try:
        operation(*args)
    except outbox.SendError as exc:
        raise ActionError(str(exc))


def _bulk_result(details: str, ids: list[str], processed: int, scope: str | None = None) -> dict:
    result = {"details": details, "marked": processed, "failed": len(ids) - processed}
    if scope:
        result["scope"] = scope
    if len(ids) <= MAX_RETURNED_IDS:
        result["email_ids"] = ids
    return result


def _require(ids: list[str]) -> list[str]:
    if not ids:
        raise ActionError("No matching emails found.")
    return ids


# ── Executors ────────────────────────────────────────────────────────────────

def _read_emails(user_id, action):
    filters = {
        "mailbox_id": action.get("mailbox_id"),
        "folder": action.get("folder"),
        "unread_only": bool(action.get("unread_only")),
        "from_email": action.get("from_email"),
        "subject": action.get("subject"),
        "keywords": action.get("keywords"),
        "date_from": _parse_datetime(action.get("date_from")),
        "date_to": _parse_datetime(action.get("date_to")),
    }
    result = inbox.list_emails(user_id, filters, limit=max(1, min(int(action.get("limit") or 10), 50)))
    return {"details": f"Fetched {len(result['emails'])} emails", "emails": result["emails"]}


def _open(user_id, email_id, details):
    store.update_emails(user_id, [email_id], {"read": True})
    return {"details": details, "email": inbox.get_email(user_id, email_id)}


def _open_email(user_id, action):
    return _open(user_id, _single_id(user_id, action), "Opened email")


def _open_latest_email(user_id, action):
    ids = _require(_query_ids(user_id, {**action, "limit": 1}, [], allow_unfiltered=True))
    return _open(user_id, ids[0], "Opened latest email")


def _search(user_id, action):
    query = str(action.get("query") or action.get("keywords") or "").strip()
    if not query:
        raise ActionError("What should I search for?")
    found = search_emails(user_id, query, action.get("mailbox_id"), limit=max(1, min(int(action.get("limit") or 10), 50)))
    return {"details": f"Found {len(found)} emails", "emails": found}


def _draft_email(user_id, action):
    return {"details": "Draft prepared", "draft": {
        "to": _addresses(action.get("to")),
        "cc": _addresses(action.get("cc")),
        "subject": action.get("subject") or "",
        "body": clean_body(action.get("body") or ""),
        "mailbox_id": _mailbox_id(user_id, action),
        "status": "draft",
    }}


def _send_email(user_id, action):
    to, body = _addresses(action.get("to")), clean_body(action.get("body") or "")
    if not to or not body:
        raise ActionError("A recipient and a message body are required.")
    _send(outbox.send_email, user_id, {
        "mailbox_id": _mailbox_id(user_id, action), "to": to, "cc": _addresses(action.get("cc")),
        "subject": str(action.get("subject") or "").strip(), "body": body,
    })
    return {"details": f"Email sent to {', '.join(to)}"}


def _draft_reply(user_id, action):
    email = store.find_email(user_id, _single_id(user_id, action))
    draft = _draft_reply_text(user_id, email, action.get("instructions") or "")
    return {"details": draft, "draft": draft}


def _reply_all_recipients(user_id: str, email: dict, mailbox_id: str) -> list[str]:
    """Original sender plus everyone on To/Cc, without the mailbox's own address."""
    mailbox = find_mailbox(user_id, mailbox_id) or {}
    candidates = [email.get("from_email", "")] + [
        person.get("email", "") for person in (email.get("to") or []) + (email.get("cc") or [])
        if isinstance(person, dict)
    ]
    seen = {(mailbox.get("email") or "").lower()}
    recipients = []
    for address in candidates:
        if address and address.lower() not in seen:
            seen.add(address.lower())
            recipients.append(address)
    return recipients


def _send_reply(user_id, action, reply_all=False):
    email = _reply_target(user_id, action)
    mailbox_id = _mailbox_id(user_id, action, email)
    if reply_all:
        to = _reply_all_recipients(user_id, email, mailbox_id)
    else:
        to = [email.get("from_email", "")]
        override = [a.lower() for a in _addresses(action.get("to"))]
        if override and to[0].lower() not in override:
            raise ActionError("A reply goes to the original sender; use send_email for someone else.")
    body = clean_body(action.get("body") or "") or _draft_reply_text(user_id, email, action.get("instructions") or "")
    _send(outbox.reply_email, user_id, email["_id"], {
        "mailbox_id": mailbox_id, "to": to, "cc": _addresses(action.get("cc")),
        "subject": str(action.get("subject") or "").strip(), "body": body,
    })
    return {"details": f"Reply sent to {', '.join(to)}"}


def _reply_all(user_id, action):
    return _send_reply(user_id, action, reply_all=True)


def _forward(user_id, action):
    email_id = _single_id(user_id, action)
    to = _addresses(action.get("to"))
    if not to:
        raise ActionError("Who should I forward it to?")
    _send(outbox.forward_email, user_id, email_id, {
        "mailbox_id": action.get("mailbox_id"), "to": to, "cc": _addresses(action.get("cc")),
        "subject": str(action.get("subject") or "").strip(), "body": clean_body(action.get("body") or ""),
    })
    return {"details": f"Forwarded to {', '.join(to)}"}


def _mover(action_name: str, verb: str):
    def run(user_id, action):
        ids = _require(target_ids(user_id, action))
        processed = store.move_emails(user_id, ids, action_name)["processed"]
        return _bulk_result(f"{verb} {processed} email(s)", ids, processed)
    return run


def _flagger(field: str, value: bool, verb: str):
    def run(user_id, action):
        ids = _require(target_ids(user_id, action))
        processed = store.update_emails(user_id, ids, {field: value})["processed"]
        return _bulk_result(f"{verb} {processed} email(s)", ids, processed)
    return run


def _whole_inbox(field: str, value: bool, only_when: dict | None, verb: str, scope: str):
    def run(user_id, action):
        extra = [only_when] if only_when else []
        ids = _query_ids(user_id, {"mailbox_id": action.get("mailbox_id"), "limit": action.get("limit")},
                         extra, allow_unfiltered=True)
        if not ids:
            return {"details": "Nothing to change in the inbox", "marked": 0, "failed": 0, "scope": scope}
        processed = store.update_emails(user_id, ids, {field: value})["processed"]
        return _bulk_result(f"{verb} {processed} inbox email(s)", ids, processed, scope)
    return run


def _snooze(user_id, action):
    ids = _require(target_ids(user_id, action))
    try:
        hours = max(1, int(action.get("hours") or 24))
    except (TypeError, ValueError):
        hours = 24
    processed = store.snooze_emails(user_id, ids, hours)["processed"]
    return _bulk_result(f"Snoozed {processed} email(s) for {hours} hours", ids, processed)


_EXECUTORS = {
    "read_emails": _read_emails,
    "open_email": _open_email,
    "open_latest_email": _open_latest_email,
    "search_emails": _search,
    "send_email": _send_email,
    "draft_email": _draft_email,
    "draft_reply": _draft_reply,
    "send_reply": _send_reply,
    "reply_all": _reply_all,
    "forward_email": _forward,
    "trash_email": _mover("trash", "Moved to trash"),
    "delete_email": _mover("trash", "Moved to trash"),
    "move_to_trash": _mover("trash", "Moved to trash"),
    "archive_email": _mover("archive", "Archived"),
    "mark_read": _flagger("read", True, "Marked as read"),
    "mark_unread": _flagger("read", False, "Marked as unread"),
    "star_email": _flagger("starred", True, "Starred"),
    "unstar_email": _flagger("starred", False, "Unstarred"),
    "mark_all_read": _whole_inbox("read", True, {"read": False}, "Marked as read", "all_unread_inbox"),
    "mark_all_unread": _whole_inbox("read", False, {"read": True}, "Marked as unread", "all_read_inbox"),
    "mark_all_starred": _whole_inbox("starred", True, None, "Starred", "all_inbox"),
    "mark_all_unstarred": _whole_inbox("starred", False, {"starred": True}, "Unstarred", "all_starred_inbox"),
    "snooze_email": _snooze,
}
ACTION_TYPES = tuple(_EXECUTORS)


def execute_action(user_id: str, action: dict) -> dict:
    action = dict(action)
    if str(action.get("mailbox_id") or "").strip().lower() in ("", "all", "*", "any"):
        action["mailbox_id"] = None
    executor = _EXECUTORS.get(action.get("type", ""))
    try:
        if not executor:
            raise ActionError(f"Unknown action type: {action.get('type')}")
        result, status = executor(user_id, action), "completed"
    except ActionError as exc:
        result, status = {"details": str(exc)}, "failed"
    except Exception as exc:
        logger.exception("Action %s failed", action.get("type"))
        result, status = {"details": f"Action failed: {exc}"}, "failed"

    target = action.get("to", "")
    return {
        **{k: v for k, v in result.items() if k != "details"},
        "id": action.get("id"),
        "type": action.get("type", "unknown"),
        "label": action.get("label", ""),
        "description": action.get("description", result.get("details", "")),
        "status": status,
        "target": ", ".join(target) if isinstance(target, list) else target,
        "execution_details": result.get("details", ""),
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }
