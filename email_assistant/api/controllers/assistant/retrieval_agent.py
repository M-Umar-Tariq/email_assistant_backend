"""
Mini Retrieval Agent for Smart Mail AI.

This agent acts as an intelligent query analyzer and retrieval planner:
It decides:
1. Intent: "email" (for any mail, calendar, meeting, composing, settings, sync, analytics, or workspace action), "general", or "off_topic".
2. HOW MANY emails to fetch (limit: exact count, or 0 for unlimited when asking for periods like 'today', 'this week', 'all unread', etc.)
3. WHICH emails to fetch (mode 'recent' vs 'search', folder, date_from, date_to, unread, starred, has_attachment, senders, search_query).
"""

import logging
import re
from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo

from api.controllers.mail.queries import FOLDERS
from api.controllers.assistant.llm import chat_json
from api.prompts import RETRIEVAL_AGENT_PROMPT

logger = logging.getLogger(__name__)

ROUTER_HISTORY_TURNS = 4
ROUTER_HISTORY_CHARS = 400
SHORT_REPLY_TOKENS = 500

# period_label values whose date_from/date_to we recompute deterministically
# rather than trust the model's own timezone arithmetic (see _period_bounds).
KNOWN_PERIODS = ("today", "yesterday", "this_week", "this_month", "last_month")

_PERIOD_PHRASES: tuple[tuple[str, str], ...] = (
    ("today", "today"),
    ("todays", "today"),
    ("yesterday", "yesterday"),
    ("this week", "this_week"),
    ("this month", "this_month"),
    ("last month", "last_month"),
)


_SENDER_FROM_PHRASES = (
    re.compile(r"(?:come\s+)?from\s+(@?[a-z0-9][\w.-]*)", re.I),
    re.compile(r"\bsent\s+by\s+(@?[a-z0-9][\w.-]*)", re.I),
    re.compile(r"\bby\s+(@?[a-z0-9][\w.-]*)", re.I),
)


def infer_senders_from_message(message: str) -> list[str]:
    """Extract sender/domain tokens from phrases like 'emails from Google'."""
    found: list[str] = []
    for pattern in _SENDER_FROM_PHRASES:
        for match in pattern.finditer(message):
            token = str(match.group(1) or "").strip().lower()
            if token and token not in found:
                found.append(token)
    return found


def infer_folder_from_message(message: str) -> str | None:
    """Detect virtual-folder scope such as Trash or Archive from the message."""
    lower = message.lower()
    if re.search(r"\b(untrash|undelete)\b", lower):
        return "trash"
    if re.search(r"\brestore\b", lower) and re.search(
        r"\b(trash|bin|inbox)\b",
        lower,
    ):
        return "trash"
    if re.search(r"\b(in trash|from trash|trash folder)\b", lower):
        return "trash"
    if re.search(r"\b(in archive|from archive|archived)\b", lower):
        return "archive"
    if re.search(r"\b(in spam|spam folder)\b", lower):
        return "spam"
    return None


def infer_period_label(message: str) -> str | None:
    """Detect calendar periods in the user message when the model omits them."""
    lower = message.lower()
    for phrase, label in _PERIOD_PHRASES:
        if phrase in lower:
            return label
    return None


def apply_period_bounds(plan: dict, tz: ZoneInfo | timezone | None, now: datetime) -> None:
    """Fill date_from/date_to from period_label using the user's timezone."""
    period_label = plan.get("period_label")
    if period_label not in KNOWN_PERIODS:
        return
    start, end = _period_bounds(period_label, tz, now)
    if start and end:
        plan["date_from"] = start
        plan["date_to"] = end - timedelta(microseconds=1)


def _parse_datetime(value) -> datetime | None:
    if not value:
        return None
    try:
        parsed = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    except ValueError:
        return None

    if not parsed.tzinfo:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed


def _optional_bool(value) -> bool | None:
    if isinstance(value, bool):
        return value
    return None


def _period_bounds(
    period_label: str,
    tz: ZoneInfo | timezone | None,
    now: datetime,
) -> tuple[datetime | None, datetime | None]:
    """Compute UTC [start, end) bounds for a known period label in code.

    The LLM is asked to do this timezone arithmetic itself, but it is prone to
    getting it subtly wrong (e.g. emitting a naive local-looking timestamp
    that later gets misread as UTC). Recomputing the common periods here
    keeps 'today'/'this week'/etc. correct no matter what the model produced.
    """
    local_now = now.astimezone(tz) if tz else now
    midnight = local_now.replace(hour=0, minute=0, second=0, microsecond=0)

    if period_label == "today":
        start, end = midnight, midnight + timedelta(days=1)
    elif period_label == "yesterday":
        start, end = midnight - timedelta(days=1), midnight
    elif period_label == "this_week":
        start = midnight - timedelta(days=midnight.weekday())
        end = start + timedelta(days=7)
    elif period_label == "this_month":
        start = midnight.replace(day=1)
        end = (start + timedelta(days=32)).replace(day=1)
    elif period_label == "last_month":
        start_of_this_month = midnight.replace(day=1)
        end = start_of_this_month
        start = (start_of_this_month - timedelta(days=1)).replace(day=1)
    else:
        return None, None

    return start.astimezone(timezone.utc), end.astimezone(timezone.utc)


def normalize_plan(raw) -> dict:
    if not isinstance(raw, dict):
        raw = {}

    fetch_all = raw.get("fetch_all") is True

    try:
        raw_limit = raw.get("limit")
        if raw_limit is None:
            limit = 0 if fetch_all else 20
        else:
            limit = int(raw_limit)
            if limit < 0:
                limit = 0
    except (TypeError, ValueError):
        limit = 0 if fetch_all else 20

    # If fetch_all was requested or limit was explicitly set to 0, it means unlimited
    if fetch_all or limit == 0:
        limit = 0
        fetch_all = True

    mode = "recent" if raw.get("mode") == "recent" else "search"

    folder = str(raw.get("folder") or "inbox").strip().lower()
    if folder not in FOLDERS:
        folder = "inbox"

    senders = raw.get("senders")
    if not isinstance(senders, list):
        senders = []

    return {
        "mode": mode,
        "folder": folder,
        "limit": limit,
        "fetch_all": fetch_all,
        "unread": _optional_bool(raw.get("unread")),
        "starred": _optional_bool(raw.get("starred")),
        "has_attachment": raw.get("has_attachment") is True,
        "date_from": _parse_datetime(raw.get("date_from")),
        "date_to": _parse_datetime(raw.get("date_to")),
        "period_label": str(raw.get("period_label") or "").strip() or None,
        "senders": [str(s).strip().lower() for s in senders if str(s).strip()],
        "search_query": str(raw.get("search_query") or "").strip() or None,
        "bulk_action": raw.get("bulk_action") is True,
        "reasoning": str(raw.get("reasoning") or "").strip() or "Standard retrieval plan.",
    }


def plan_retrieval(
    message: str,
    history: list[dict],
    tz: ZoneInfo | None,
) -> tuple[str, dict]:
    """Execute the Mini Retrieval Agent to classify intent and plan email fetching."""
    now = datetime.now(timezone.utc)

    recent_messages = []
    for turn in history[-ROUTER_HISTORY_TURNS:]:
        role = turn.get("role", "user")
        content = str(turn.get("content", ""))[:ROUTER_HISTORY_CHARS]
        recent_messages.append(f"{role}: {content}")

    recent_turns = "\n".join(recent_messages)
    utc_time = now.isoformat()
    local_time = now.astimezone(tz).isoformat() if tz else now.isoformat()

    prompt = (
        f"Current UTC time: {utc_time}\n"
        f"User local time: {local_time}\n"
    )
    if tz:
        prompt += f"User timezone: {getattr(tz, 'key', local_time[-6:])}\n"
    if recent_turns:
        prompt += f"Conversation context:\n{recent_turns}\n"
    prompt += f"Latest user message:\n{message}"

    try:
        parsed = chat_json(
            RETRIEVAL_AGENT_PROMPT,
            prompt,
            temperature=0,
            max_tokens=SHORT_REPLY_TOKENS,
            tier="fast",
        )
    except Exception as exc:
        logger.warning("Retrieval Agent call failed: %s, using fallback plan", exc)
        return "email", normalize_plan({})

    valid_intents = ("email", "general", "off_topic")
    intent = parsed.get("intent")
    if intent not in valid_intents:
        intent = "email"

    plan = normalize_plan(parsed.get("plan"))

    if not plan.get("period_label"):
        inferred = infer_period_label(message)
        if inferred:
            plan["period_label"] = inferred
            if plan.get("mode") != "search":
                plan["fetch_all"] = True
                plan["limit"] = 0

    apply_period_bounds(plan, tz, now)

    inferred_folder = infer_folder_from_message(message)
    if inferred_folder:
        plan["folder"] = inferred_folder
        plan["fetch_all"] = True
        plan["limit"] = 0

    if not plan.get("senders"):
        inferred_senders = infer_senders_from_message(message)
        if inferred_senders:
            plan["senders"] = inferred_senders
            plan["fetch_all"] = True
            plan["limit"] = 0
            if plan.get("mode") != "search":
                plan["mode"] = "recent"

    logger.info(
        "Retrieval Agent decision for '%s': intent=%s, folder=%s, limit=%s (fetch_all=%s), mode=%s, reasoning=%s",
        message,
        intent,
        plan["folder"],
        plan["limit"],
        plan["fetch_all"],
        plan["mode"],
        plan["reasoning"],
    )

    return intent, plan
