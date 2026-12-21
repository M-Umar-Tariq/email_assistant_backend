"""Services for the conversational email and workspace assistant."""

import json
import logging
import re

from datetime import datetime, timezone
from zoneinfo import ZoneInfo

from api.controllers.assistant import dal
from api.controllers.assistant.action_binding import bind_actions_to_retrieval
from api.controllers.assistant.action_synthesis import synthesize_draft_action
from api.controllers.assistant.retrieval_agent import plan_retrieval, normalize_plan
from api.controllers.assistant.actions import ACTION_TYPES
from api.controllers.calendar import services as calendar_services
from api.controllers.calendar import services as meeting_suggestions
from api.controllers.settings.services import (
    get_settings,
    get_user_preferences_prompt,
)
from api.controllers.assistant.profile import get_profile

from api.controllers.assistant.ai_context import (
    build_context,
    format_now,
    parse_timezone,
)

from api.controllers.assistant.tools import ASSISTANT_TOOLS
from api.controllers.assistant.llm import (
    chat_multi,
    chat_stream,
    chat_with_tools,
    chat_with_tools_stream,
)
from api.controllers.assistant.vector_store import ranked_email_ids
from api.prompts import (
    ACTION_GUIDE,
    ANSWER_RULES,
    BULK_ACTION_CONTEXT,
    CURRENT_TIME_LINE,
    FOLDER_NOTE,
    GENERAL_PROMPT,
    MAILBOX_SYSTEM_PROMPT,
    NO_EMAIL_CONTEXT,
    OFF_TOPIC_PROMPT,
    PERIOD_NOTE,
)


logger = logging.getLogger(__name__)


# --------------------------------------------------
# Constants
# --------------------------------------------------

_EMAIL_ADDRESS = re.compile(
    r"[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}"
)

MIN_EMAILS = 5
MAX_EMAILS = 50
DEFAULT_EMAILS = 20

SENDER_MATCH_LIMIT = 15

HISTORY_TURNS = 8
ROUTER_HISTORY_TURNS = 4
ROUTER_HISTORY_CHARS = 400

SHORT_REPLY_TOKENS = 400
FULL_REPLY_TOKENS = 3000

MAX_CITED_SOURCES = 10

FALLBACK_WORD_LENGTH = 4
MAX_FALLBACK_WORDS = 8


# --------------------------------------------------
# Parse Date and Boolean Values
# --------------------------------------------------

def _parse_datetime(value) -> datetime | None:

    if not value:
        return None

    try:
        parsed = datetime.fromisoformat(
            str(value).replace("Z", "+00:00")
        )

    except ValueError:
        return None

    if not parsed.tzinfo:
        parsed = parsed.replace(tzinfo=timezone.utc)

    return parsed


def _optional_bool(value) -> bool | None:

    if isinstance(value, bool):
        return value

    return None


def _no_emails_message(plan: dict) -> str:
    """Describe an empty result in terms of the filters actually applied.

    Without this, a combined query like unread+today reads as "no emails at
    all for today", which is misleading when today's emails exist but are
    all already read.
    """

    period = (plan.get("period_label") or "").replace("_", " ")

    qualifiers = []
    if plan.get("unread") is True:
        qualifiers.append("unread")
    elif plan.get("unread") is False:
        qualifiers.append("read")
    if plan.get("starred"):
        qualifiers.append("starred")
    if plan.get("has_attachment"):
        qualifiers.append("with attachments")

    qualifier = f"{' '.join(qualifiers)} " if qualifiers else ""

    folder = plan.get("folder")
    location = f" in {folder}" if folder and folder != "inbox" else ""

    return f"You have no {qualifier}emails for {period}{location}."


# --------------------------------------------------
# Route User Message via Mini Retrieval Agent
# --------------------------------------------------

def _normalize_plan(raw) -> dict:
    return normalize_plan(raw)


def route(
    message: str,
    history: list[dict],
    tz: ZoneInfo | None,
) -> tuple[str, dict]:
    """Execute the Mini Retrieval Decision Agent to classify intent and plan email fetching."""
    return plan_retrieval(message, history, tz)


# --------------------------------------------------
# Keyword Search Fallback
# --------------------------------------------------

def _keyword_fallback(
    user_id: str,
    mailbox_id: str | None,
    message: str,
    limit: int,
    folder: str = "inbox",
) -> list[dict]:

    pattern = rf"\w{{{FALLBACK_WORD_LENGTH},}}"

    words = re.findall(pattern, message)

    escaped_words = [
        re.escape(word)
        for word in words
    ]

    keywords = escaped_words[:MAX_FALLBACK_WORDS]

    return dal.find_keyword_fallback_emails(
        user_id,
        mailbox_id,
        keywords,
        limit,
        folder=folder,
    )


# --------------------------------------------------
# Semantic Email Search
# --------------------------------------------------

def _searched_emails(
    user_id: str,
    mailbox_id: str | None,
    message: str,
    limit: int,
    folder: str = "inbox",
) -> list[dict]:

    try:
        ranked = ranked_email_ids(
            user_id,
            message,
            mailbox_id,
            limit,
        )

    except Exception as exc:
        logger.warning(
            "Semantic search unavailable, using keyword search: %s",
            exc,
        )

        return _keyword_fallback(
            user_id,
            mailbox_id,
            message,
            limit,
            folder=folder,
        )

    order = {}

    for position, (email_id, _) in enumerate(ranked):
        order[email_id] = position

    docs = dal.find_emails_by_ids(
        user_id,
        list(order),
    )

    docs = sorted(
        docs,
        key=lambda doc: order[doc["_id"]],
    )

    return docs


# --------------------------------------------------
# Find Emails by Sender Address
# --------------------------------------------------

def _emails_from_addresses(
    user_id: str,
    mailbox_id: str | None,
    message: str,
    folder: str = "inbox",
) -> list[dict]:

    matches = _EMAIL_ADDRESS.findall(message)

    addresses = list({
        address.lower()
        for address in matches
    })

    return dal.find_emails_from_addresses(
        user_id,
        mailbox_id,
        addresses,
        SENDER_MATCH_LIMIT,
        folder=folder,
    )


# --------------------------------------------------
# Retrieve Relevant Emails
# --------------------------------------------------

def retrieve(
    user_id: str,
    mailbox_id: str | None,
    message: str,
    plan: dict,
) -> list[dict]:

    if plan.get("bulk_action"):
        return []

    search_query = plan.get("search_query") or message
    folder = plan.get("folder") or "inbox"

    if plan.get("mode") == "recent":
        docs = dal.find_recent_emails(
            user_id,
            mailbox_id,
            plan,
        )

        has_period = (
            plan.get("date_from")
            or plan.get("date_to")
            or plan.get("period_label")
        )

        if not docs and not has_period:
            search_limit = plan.get("limit") or 25
            docs = _searched_emails(
                user_id,
                mailbox_id,
                search_query,
                search_limit,
                folder=folder,
            )

    else:
        search_limit = plan.get("limit") or 25
        docs = _searched_emails(
            user_id,
            mailbox_id,
            search_query,
            search_limit,
            folder=folder,
        )

    address_emails = _emails_from_addresses(
        user_id,
        mailbox_id,
        message,
        folder=folder,
    )
    if plan.get("senders"):
        sender_limit = plan.get("limit") or 20
        sender_matches = dal.find_emails_from_addresses(
            user_id,
            mailbox_id,
            plan["senders"],
            sender_limit,
            folder=folder,
        )
        address_emails.extend(sender_matches)

    merged = []
    seen = set()

    for doc in address_emails + docs:
        email_id = doc["_id"]

        if email_id not in seen:
            seen.add(email_id)
            merged.append(doc)

    return merged


# --------------------------------------------------
# Action Extraction Pattern
# --------------------------------------------------

_ACTIONS_BLOCK = re.compile(
    r"```actions?\s*\n(.*?)\n?```",
    re.DOTALL,
)


# --------------------------------------------------
# Build Human-Readable Action Label & Description
# --------------------------------------------------

def _describe_action(action: dict) -> tuple[str, str]:
    """Generate a clear human-readable (label, description) for any action."""
    atype = action.get("type", "")
    explicit_label = str(action.get("label") or "").strip()
    explicit_desc = str(action.get("description") or "").strip()

    to_raw = action.get("to")
    if isinstance(to_raw, list):
        to_str = ", ".join(str(x) for x in to_raw if x)
    else:
        to_str = str(to_raw or "").strip()

    subject = str(action.get("subject") or "").strip()
    body = str(action.get("body") or "").strip()
    from_email = str(action.get("from_email") or "").strip()
    keywords = str(action.get("keywords") or "").strip()
    sender_tokens = action.get("senders")
    if not isinstance(sender_tokens, list):
        sender_tokens = []

    target_hint = ""
    if sender_tokens:
        target_hint = f" from {', '.join(str(s) for s in sender_tokens)}"
    elif from_email:
        target_hint = f" from {from_email}"
    elif subject:
        target_hint = f' ("{subject}")'
    elif keywords:
        target_hint = f' matching "{keywords}"'

    if atype == "send_email":
        label = explicit_label or (f"Send email to {to_str}" if to_str else "Send email")
        desc = explicit_desc or (f"Subject: {subject}\n\n{body}" if subject or body else label)
        return label, desc

    if atype == "draft_email":
        label = explicit_label or (f"Draft email to {to_str}" if to_str else "Prepare email draft")
        desc = explicit_desc or (f"Subject: {subject}\n\n{body}" if subject or body else label)
        return label, desc

    if atype in ("send_reply", "reply_all"):
        prefix = "Reply all" if atype == "reply_all" else "Send reply"
        label = explicit_label or f"{prefix}{target_hint}"
        desc = explicit_desc or (body if body else label)
        return label, desc

    if atype == "forward_email":
        label = explicit_label or (f"Forward email to {to_str}" if to_str else "Forward email")
        desc = explicit_desc or (f"Note: {body}" if body else f"Forward{target_hint} to {to_str}")
        return label, desc

    if atype == "draft_reply":
        instr = str(action.get("instructions") or "").strip()
        label = explicit_label or f"Draft reply{target_hint}"
        desc = explicit_desc or (f"Instructions: {instr}" if instr else label)
        return label, desc

    if atype in ("trash_email", "delete_email", "move_to_trash"):
        if action.get("permanent"):
            label = explicit_label or f"Permanently delete email(s){target_hint}"
        else:
            label = explicit_label or f"Move email(s) to Trash{target_hint}"
        return label, explicit_desc or label

    if atype == "permanent_delete_email":
        label = explicit_label or f"Permanently delete email(s){target_hint}"
        return label, explicit_desc or label

    if atype == "archive_email":
        label = explicit_label or f"Archive email(s){target_hint}"
        return label, explicit_desc or label

    if atype == "move_to_spam":
        label = explicit_label or f"Move email(s) to Spam{target_hint}"
        return label, explicit_desc or label

    if atype == "restore_to_inbox":
        label = explicit_label or f"Restore email(s) to Inbox{target_hint}"
        return label, explicit_desc or label

    if atype == "mark_read":
        label = explicit_label or f"Mark email(s) as read{target_hint}"
        return label, explicit_desc or label

    if atype == "mark_unread":
        label = explicit_label or f"Mark email(s) as unread{target_hint}"
        return label, explicit_desc or label

    if atype == "star_email":
        label = explicit_label or f"Star email(s){target_hint}"
        return label, explicit_desc or label

    if atype == "unstar_email":
        label = explicit_label or f"Remove star from email(s){target_hint}"
        return label, explicit_desc or label

    if atype == "set_priority":
        prio = str(action.get("priority") or "high").lower()
        label = explicit_label or f"Set priority to {prio.upper()}{target_hint}"
        return label, explicit_desc or label

    if atype in ("add_label", "remove_label"):
        labels = action.get("labels") or action.get("label") or ""
        if isinstance(labels, list):
            lstr = ", ".join(str(x) for x in labels)
        else:
            lstr = str(labels)
        verb = "Add label" if atype == "add_label" else "Remove label"
        label = explicit_label or f"{verb} '{lstr}'{target_hint}"
        return label, explicit_desc or label

    if atype == "snooze_email":
        hrs = action.get("hours") or 24
        label = explicit_label or f"Snooze email(s) for {hrs}h{target_hint}"
        return label, explicit_desc or label

    if atype == "unsnooze_email":
        label = explicit_label or f"Unsnooze email(s){target_hint}"
        return label, explicit_desc or label

    if atype == "create_meeting":
        title = action.get("title") or "Meeting"
        start = action.get("start") or ""
        label = explicit_label or f"Schedule meeting: {title}"
        desc = explicit_desc or f"Start: {start}"
        return label, desc

    if atype == "update_meeting":
        title = action.get("title") or action.get("current_title") or "Meeting"
        label = explicit_label or f"Update meeting: {title}"
        return label, explicit_desc or label

    if atype == "delete_meeting":
        title = action.get("title") or "Meeting"
        label = explicit_label or f"Cancel meeting: {title}"
        return label, explicit_desc or label

    if atype == "add_email_meeting_to_calendar":
        label = explicit_label or f"Add meeting invite to calendar{target_hint}"
        return label, explicit_desc or label

    if atype == "dismiss_meeting_suggestion":
        label = explicit_label or f"Dismiss meeting suggestion{target_hint}"
        return label, explicit_desc or label

    if atype == "sync_mailboxes":
        label = explicit_label or "Sync connected mailboxes now"
        return label, explicit_desc or label

    if atype == "relabel_inbox":
        label = explicit_label or "Re-run AI classification on inbox"
        return label, explicit_desc or label

    if atype == "update_settings":
        label = explicit_label or "Update assistant & sync settings"
        return label, explicit_desc or label

    if atype == "create_label_rule":
        name = action.get("name") or ""
        label = explicit_label or f"Create AI label rule '{name}'"
        return label, explicit_desc or str(action.get("instruction") or label)

    if atype == "delete_label_rule":
        name = action.get("name") or ""
        label = explicit_label or f"Delete AI label rule '{name}'"
        return label, explicit_desc or label

    if atype == "submit_feedback":
        label = explicit_label or "Submit feedback"
        return label, explicit_desc or str(action.get("message") or label)

    default_label = explicit_label or atype.replace("_", " ").capitalize()
    return default_label, explicit_desc or default_label


def _fallback_answer_for_actions(actions: list[dict]) -> str:
    """Build a conversational markdown summary when the model emitted only tool calls."""
    lines = []
    for act in actions:
        atype = act.get("type", "")
        label = act.get("label", "")
        if atype in ("send_email", "draft_email"):
            to_val = act.get("to")
            to_str = ", ".join(to_val) if isinstance(to_val, list) else str(to_val or "")
            subj = act.get("subject") or "(no subject)"
            body = act.get("body") or ""
            lines.append(
                f"I have prepared the email to **{to_str}**:\n\n"
                f"**Subject:** {subj}\n\n"
                f"{body}"
            )
        elif atype in ("send_reply", "reply_all"):
            body = act.get("body") or ""
            lines.append(f"**{label}**\n\n{body}")
        elif atype == "forward_email":
            to_val = act.get("to")
            to_str = ", ".join(to_val) if isinstance(to_val, list) else str(to_val or "")
            body = act.get("body") or ""
            note = f"\n\n**Note:** {body}" if body else ""
            lines.append(f"Forwarding the email to **{to_str}**.{note}")
        else:
            lines.append(f"• **{label}**")

    return "\n\n".join(lines) if lines else "I have prepared your requested action."


# --------------------------------------------------
# Format Conversation History
# --------------------------------------------------

def _history_messages(history: list[dict]) -> list[dict]:
    """Prepare previous messages and their referenced email IDs."""

    messages = []

    for turn in history[-HISTORY_TURNS:]:

        if turn.get("role") in ("assistant", "ai", "bot"):
            role = "assistant"
        else:
            role = "user"

        content = str(
            turn.get("content") or ""
        ).strip()

        if not content:
            continue

        sources = [
            source
            for source in turn.get("sources") or []
            if isinstance(source, dict)
        ]

        cited = []

        for source in sources:
            email_id = (
                source.get("email_id")
                or source.get("emailId")
            )

            if email_id:
                subject = source.get("subject", "")

                cited.append(
                    f'  - ID: {email_id} Subject: "{subject}"'
                )

        if role == "assistant" and cited:
            content += (
                "\n\n[Emails referenced in this turn:\n"
                + "\n".join(cited)
                + "]"
            )

        messages.append({
            "role": role,
            "content": content,
        })

    return messages


# --------------------------------------------------
# Extract Email Actions
# --------------------------------------------------

def extract_actions(
    text: str,
    mailbox_id: str | None,
) -> list[dict]:

    actions = []
    timestamp = datetime.now(timezone.utc)

    blocks = _ACTIONS_BLOCK.findall(text)

    for block in blocks:

        try:
            parsed = json.loads(block.strip())

        except json.JSONDecodeError:
            continue

        if isinstance(parsed, list):
            parsed_actions = parsed
        else:
            parsed_actions = [parsed]

        for action in parsed_actions:

            if not isinstance(action, dict):
                continue

            if action.get("type") not in ACTION_TYPES:
                continue

            if mailbox_id and not action.get("mailbox_id"):
                action["mailbox_id"] = mailbox_id

            label, description = _describe_action(action)

            action.update(
                id=f"act-{len(actions)}-{int(timestamp.timestamp())}",
                label=label,
                description=description,
                requires_approval=True,
                status="awaiting_approval",
                timestamp=timestamp.isoformat(),
            )

            actions.append(action)

    return actions


# --------------------------------------------------
# Extract Actions from Native Tools and Fallback Text
# --------------------------------------------------

def extract_actions_from_tools_and_text(
    tool_calls: list[dict],
    text: str,
    mailbox_id: str | None,
) -> list[dict]:
    """Extract proposed actions from native tool calls or fallback markdown blocks."""

    actions = []
    timestamp = datetime.now(timezone.utc)

    # Priority 1: Native OpenAI tool calls
    for call in tool_calls:
        tool_name = call.get("name")
        args = call.get("arguments") or {}

        if tool_name not in ACTION_TYPES:
            continue

        action = {
            "type": tool_name,
            **args,
        }

        if mailbox_id and not action.get("mailbox_id"):
            action["mailbox_id"] = mailbox_id

        label, description = _describe_action(action)

        action.update(
            id=f"act-{len(actions)}-{int(timestamp.timestamp())}",
            label=label,
            description=description,
            requires_approval=True,
            status="awaiting_approval",
            timestamp=timestamp.isoformat(),
        )

        actions.append(action)

    # Priority 2: Fallback to markdown action blocks if no native tool calls were emitted
    if not actions:
        actions.extend(extract_actions(text, mailbox_id))

    return actions


def _stamp_proposed_actions(
    actions: list[dict],
    mailbox_id: str | None,
) -> list[dict]:
    """Ensure every proposed action has client-facing metadata."""
    stamped: list[dict] = []
    timestamp = datetime.now(timezone.utc)

    for index, raw in enumerate(actions):
        action = dict(raw)
        if action.get("id"):
            stamped.append(action)
            continue

        if mailbox_id and not action.get("mailbox_id"):
            action["mailbox_id"] = mailbox_id

        label, description = _describe_action(action)
        action.update(
            id=f"act-{index}-{int(timestamp.timestamp())}",
            label=label,
            description=description,
            requires_approval=True,
            status="awaiting_approval",
            timestamp=timestamp.isoformat(),
        )
        stamped.append(action)

    return stamped


# --------------------------------------------------
# Generate Simple Conversation Reply
# --------------------------------------------------

def _simple_reply(
    system_prompt: str,
    message: str,
    history: list[dict],
    tz,
) -> dict:

    messages = [
        {
            "role": "system",
            "content": system_prompt + CURRENT_TIME_LINE.format(formatted_now=format_now(tz)),
        }
    ]

    recent_history = _history_messages(history)[-4:]

    messages.extend(recent_history)

    messages.append({
        "role": "user",
        "content": message,
    })

    reply = chat_multi(
        messages,
        temperature=0.5,
        max_tokens=SHORT_REPLY_TOKENS,
        tier="fast",
    ).strip()

    return {
        "answer": reply,
        "sources": [],
        "actions": [],
    }


# --------------------------------------------------
# Build Email Assistant System Prompt
# --------------------------------------------------

def _system_prompt(
    user_id: str,
    docs: list[dict],
    plan: dict,
    tz,
    mailbox_id: str | None = None,
) -> str:

    # Get user's mailboxes
    mailboxes = dal.list_user_mailboxes(user_id)

    # Get user's key contacts
    profile = get_profile(user_id)

    contacts = []

    for contact in profile.get("key_contacts", []):
        if contact.get("email"):
            contacts.append({
                "name": contact.get("name", ""),
                "email": contact.get("email", ""),
            })

    # Get user preferences and current settings
    preferences = get_user_preferences_prompt(user_id)
    try:
        current_settings = get_settings(user_id)
        settings_summary = {
            "auto_sync_minutes": current_settings.get("auto_sync_minutes"),
            "daily_briefing": current_settings.get("daily_briefing"),
            "critical_alerts": current_settings.get("critical_alerts"),
            "ai_suggestions": current_settings.get("ai_suggestions"),
            "auto_labeling": current_settings.get("auto_labeling"),
            "thread_summaries": current_settings.get("thread_summaries"),
            "ai_label_rules": [
                {"name": r.get("name"), "instruction": r.get("instruction")}
                for r in (current_settings.get("ai_label_rules") or [])
            ],
        }
    except Exception:
        settings_summary = {}

    # Get user's calendar meetings & pending email meeting invites
    try:
        meetings = calendar_services.list_meetings(user_id, None, None, mailbox_id)[:20]
    except Exception:
        meetings = []

    try:
        pending_invites_data = meeting_suggestions.list_emails_with_meetings(
            user_id,
            mailbox_id,
            status="pending",
        )
        pending_invites = [
            {
                "email_id": e.get("id") or e.get("_id"),
                "subject": e.get("subject"),
                "from": e.get("from_email"),
                "detected_meeting": e.get("detected_meeting"),
            }
            for e in (pending_invites_data.get("emails") or [])[:10]
        ]
    except Exception:
        pending_invites = []

    period_label = plan.get("period_label")
    period = PERIOD_NOTE.format(period=period_label.replace("_", " ")) if period_label else ""
    folder = plan.get("folder")
    folder_note = FOLDER_NOTE.format(folder=folder) if folder and folder != "inbox" else ""
    if plan["bulk_action"]:
        context = BULK_ACTION_CONTEXT
    else:
        context = build_context(docs, tz) or NO_EMAIL_CONTEXT

    return MAILBOX_SYSTEM_PROMPT.format(
        formatted_now=format_now(tz),
        period=period,
        folder_note=folder_note,
        preferences=preferences,
        mailboxes=json.dumps(mailboxes),
        contacts=json.dumps(contacts),
        meetings=json.dumps(meetings),
        pending_invites=json.dumps(pending_invites),
        settings_summary=json.dumps(settings_summary),
        answer_rules=ANSWER_RULES,
        action_guide=ACTION_GUIDE.format(
            action_types=", ".join(ACTION_TYPES),
            meeting_now=format_now(None),
        ),
        email_count=len(docs),
        context=context,
    )


# --------------------------------------------------
# Main Assistant Function
# --------------------------------------------------

def ask(
    user_id: str,
    message: str,
    mailbox_id: str | None = None,
    history: list[dict] | None = None,
    timezone_name: str | None = None,
) -> dict:
    """Answer a user message and return answer, sources, and actions."""

    history = [
        turn
        for turn in history or []
        if isinstance(turn, dict)
    ]

    tz = (
        parse_timezone(timezone_name)
        or parse_timezone(
            (dal.find_user_by_id(user_id) or {}).get("timezone")
        )
    )

    intent, plan = route(
        message,
        _history_messages(history),
        tz,
    )

    if intent == "general":
        return _simple_reply(
            GENERAL_PROMPT,
            message,
            history,
            tz,
        )

    if intent == "off_topic":
        return _simple_reply(
            OFF_TOPIC_PROMPT,
            message,
            history,
            tz,
        )

    docs = retrieve(
        user_id,
        mailbox_id,
        message,
        plan,
    )

    if (
        not docs
        and not plan["bulk_action"]
        and plan["period_label"]
    ):
        return {
            "answer": _no_emails_message(plan),
            "sources": [],
            "actions": [],
        }

    messages = [
        {
            "role": "system",
            "content": _system_prompt(
                user_id,
                docs,
                plan,
                tz,
                mailbox_id=mailbox_id,
            ),
        }
    ]

    messages.extend(
        _history_messages(history)
    )

    messages.append({
        "role": "user",
        "content": message,
    })

    reply, tool_calls = chat_with_tools(
        messages,
        tools=ASSISTANT_TOOLS,
        temperature=0.4,
        max_tokens=FULL_REPLY_TOKENS,
        tier="flagship",
    )

    answer = _ACTIONS_BLOCK.sub("", reply).strip()

    sources = []

    for doc in docs[:MAX_CITED_SOURCES]:
        sources.append({
            "email_id": doc["_id"],
            "subject": doc.get("subject", ""),
        })

    actions = extract_actions_from_tools_and_text(
        tool_calls,
        reply,
        mailbox_id,
    )
    if not actions:
        draft = synthesize_draft_action(message, plan, docs)
        if draft:
            actions = [draft]
    actions = bind_actions_to_retrieval(
        actions,
        docs,
        plan,
        mailbox_id,
    )
    actions = _stamp_proposed_actions(actions, mailbox_id)

    if not answer and actions:
        answer = _fallback_answer_for_actions(actions)

    return {
        "answer": answer,
        "sources": sources,
        "actions": actions,
    }


# --------------------------------------------------
# Stream Assistant Response (Server-Sent Events)
# --------------------------------------------------

def stream_ask(
    user_id: str,
    message: str,
    mailbox_id: str | None = None,
    history: list[dict] | None = None,
    timezone_name: str | None = None,
):
    """Stream assistant response as SSE events in real-time."""

    history = [
        turn
        for turn in history or []
        if isinstance(turn, dict)
    ]

    tz = (
        parse_timezone(timezone_name)
        or parse_timezone(
            (dal.find_user_by_id(user_id) or {}).get("timezone")
        )
    )

    intent, plan = route(
        message,
        _history_messages(history),
        tz,
    )

    if intent in ("general", "off_topic"):
        prompt = GENERAL_PROMPT if intent == "general" else OFF_TOPIC_PROMPT
        messages = [
            {
                "role": "system",
                "content": prompt + CURRENT_TIME_LINE.format(formatted_now=format_now(tz)),
            }
        ]
        recent_history = _history_messages(history)[-4:]
        messages.extend(recent_history)
        messages.append({
            "role": "user",
            "content": message,
        })

        yield "event: sources\ndata: []\n\n"

        full_tokens = []
        for token in chat_stream(
            messages,
            temperature=0.5,
            max_tokens=SHORT_REPLY_TOKENS,
            tier="fast",
        ):
            full_tokens.append(token)
            yield f"event: delta\ndata: {json.dumps({'text': token})}\n\n"

        full_reply = "".join(full_tokens).strip()
        done_payload = {
            "answer": full_reply,
            "sources": [],
            "actions": [],
        }
        yield f"event: done\ndata: {json.dumps(done_payload)}\n\n"
        return

    docs = retrieve(
        user_id,
        mailbox_id,
        message,
        plan,
    )

    sources = [
        {
            "email_id": doc["_id"],
            "subject": doc.get("subject", ""),
        }
        for doc in docs[:MAX_CITED_SOURCES]
    ]

    yield f"event: sources\ndata: {json.dumps(sources)}\n\n"

    if not docs and not plan["bulk_action"] and plan["period_label"]:
        no_mail_msg = _no_emails_message(plan)
        yield f"event: delta\ndata: {json.dumps({'text': no_mail_msg})}\n\n"
        done_payload = {
            "answer": no_mail_msg,
            "sources": [],
            "actions": [],
        }
        yield f"event: done\ndata: {json.dumps(done_payload)}\n\n"
        return

    messages = [
        {
            "role": "system",
            "content": _system_prompt(
                user_id,
                docs,
                plan,
                tz,
                mailbox_id=mailbox_id,
            ),
        }
    ]

    messages.extend(_history_messages(history))
    messages.append({
        "role": "user",
        "content": message,
    })

    full_tokens = []
    tool_calls = []

    for event_type, data in chat_with_tools_stream(
        messages,
        tools=ASSISTANT_TOOLS,
        temperature=0.4,
        max_tokens=FULL_REPLY_TOKENS,
        tier="flagship",
    ):
        if event_type == "delta":
            full_tokens.append(data)
            yield f"event: delta\ndata: {json.dumps({'text': data})}\n\n"
        elif event_type == "tool_calls":
            tool_calls = data

    raw_reply = "".join(full_tokens)
    answer = _ACTIONS_BLOCK.sub("", raw_reply).strip()
    actions = extract_actions_from_tools_and_text(
        tool_calls,
        raw_reply,
        mailbox_id,
    )
    if not actions:
        draft = synthesize_draft_action(message, plan, docs)
        if draft:
            actions = [draft]
    actions = bind_actions_to_retrieval(
        actions,
        docs,
        plan,
        mailbox_id,
    )
    actions = _stamp_proposed_actions(actions, mailbox_id)

    if not answer and actions:
        answer = _fallback_answer_for_actions(actions)
        yield f"event: delta\ndata: {json.dumps({'text': answer})}\n\n"

    if actions:
        yield f"event: actions\ndata: {json.dumps(actions)}\n\n"

    done_payload = {
        "answer": answer,
        "sources": sources,
        "actions": actions,
    }
    yield f"event: done\ndata: {json.dumps(done_payload)}\n\n"


def get_assistant_suggestions(user_id: str, mailbox_id: str | None = None) -> list[dict]:
    """Suggest urgent unread emails and inbox prioritization."""
    from api.controllers.mail.queries import folder_clauses
    from database.db import email_metadata_col

    urgent_limit = 5

    if mailbox_id in ("", "null", "all"):
        mailbox_id = None

    inbox_conditions = folder_clauses(
        user_id,
        "inbox",
        mailbox_id=mailbox_id,
    )

    unread_query = {
        "$and": [
            *inbox_conditions,
            {"read": False},
        ]
    }

    urgent_query = {
        "$and": [
            unread_query,
            {"priority": "high"},
        ]
    }

    urgent_emails = (
        email_metadata_col()
        .find(
            urgent_query,
            {
                "from_name": 1,
                "from_email": 1,
                "subject": 1,
            },
        )
        .sort("date", -1)
        .limit(urgent_limit)
    )

    items = []
    for email in urgent_emails:
        sender = (
            email.get("from_name")
            or email.get("from_email", "")
        )
        items.append({
            "id": email["_id"],
            "title": f"Urgent from {sender}",
            "description": email.get("subject", ""),
            "urgency": "high",
            "action_label": "View & Respond",
            "type": "view",
            "email_id": email["_id"],
        })

    unread_count = email_metadata_col().count_documents(unread_query)

    if unread_count > 0:
        items.append({
            "id": "triage",
            "title": (
                f"{unread_count} unread email"
                f"{'s' if unread_count != 1 else ''}"
            ),
            "description": "Ask me to summarize or prioritize your inbox.",
            "urgency": "medium",
            "action_label": "Prioritize Inbox",
            "type": "chat",
            "email_id": None,
        })

    return items
