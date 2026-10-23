"""The conversational email assistant used by the web app and the mobile app.

Flow: work out what the user is asking (route) -> load the emails that matter
(retrieve) -> answer with the model. When the user asks for something to be done,
the model appends a fenced ```actions block; those actions are returned for the user
to approve and are carried out by the `assistant_actions` controller.
"""

import json
import logging
import re
from datetime import datetime, timezone
from zoneinfo import ZoneInfo

from api.authentication import find_user
from api.controllers.assistant_actions.services import ACTION_TYPES
from api.controllers.search.services import ranked_email_ids
from api.controllers.settings.services import get_user_preferences_prompt
from api.controllers.user_profile.services import get_profile
from api.emails.queries import folder_clauses
from api.utils.ai_context import build_context, format_now, parse_timezone
from api.utils.llm import chat_json, chat_multi
from database.db import email_metadata_col, mailboxes_col

logger = logging.getLogger(__name__)

_EMAIL_ADDRESS = re.compile(r"[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}")
_PROJECTION = {"thread_replies.body_html": 0}


_ROUTER_PROMPT = """You route messages for Smart Mail AI, an email assistant.
Classify the user's LATEST message (use the conversation for pronouns like "it"/"that one"/"yeh wala"):
- "email": anything about their mailbox, emails, contacts, replies, inbox actions.
- "general": greetings, thanks, or "what can you do".
- "off_topic": requests unrelated to email.
When unsure choose "email".

For "email" also return a retrieval plan:
- mode: "recent" for time periods, latest/newest, unread/starred lists, bulk inbox actions;
        "search" for topics, people, subjects or questions about content.
- limit: 5-50 emails to load.
- unread / starred: true, false or null.
- has_attachment: true or null.
- date_from / date_to: ISO-8601 UTC datetimes or null (compute from the times given below).
- period_label: short label like "today" or "this_week", or null.
- bulk_action: true when the user wants an action on the whole inbox (mark all read, star all, ...).

Return JSON only: {"intent": "...", "plan": {...} | null}"""


def _parse_datetime(value) -> datetime | None:
    if not value:
        return None
    try:
        parsed = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    except ValueError:
        return None
    return parsed if parsed.tzinfo else parsed.replace(tzinfo=timezone.utc)


def _optional_bool(value) -> bool | None:
    return value if isinstance(value, bool) else None


def _normalize_plan(raw) -> dict:
    raw = raw if isinstance(raw, dict) else {}
    try:
        limit = max(5, min(50, int(raw.get("limit") or 20)))
    except (TypeError, ValueError):
        limit = 20
    return {
        "mode": "recent" if raw.get("mode") == "recent" else "search",
        "limit": limit,
        "unread": _optional_bool(raw.get("unread")),
        "starred": _optional_bool(raw.get("starred")),
        "has_attachment": raw.get("has_attachment") is True,
        "date_from": _parse_datetime(raw.get("date_from")),
        "date_to": _parse_datetime(raw.get("date_to")),
        "period_label": str(raw.get("period_label") or "").strip() or None,
        "bulk_action": raw.get("bulk_action") is True,
    }


def route(message: str, history: list[dict], tz: ZoneInfo | None) -> tuple[str, dict]:
    """Return (intent, retrieval plan)."""
    now = datetime.now(timezone.utc)
    recent_turns = "\n".join(f"{m['role']}: {m['content'][:400]}" for m in history[-4:])
    prompt = (
        f"Current UTC time: {now.isoformat()}\n"
        f"User local time: {now.astimezone(tz).isoformat() if tz else now.isoformat()}\n"
        + (f"Conversation so far:\n{recent_turns}\n" if recent_turns else "")
        + f"Latest user message:\n{message}"
    )
    try:
        parsed = chat_json(_ROUTER_PROMPT, prompt, temperature=0, max_tokens=400)
    except Exception as exc:
        logger.warning("Assistant router failed: %s", exc)
        return "email", _normalize_plan({})
    intent = parsed.get("intent") if parsed.get("intent") in ("email", "general", "off_topic") else "email"
    return intent, _normalize_plan(parsed.get("plan"))


def _recent_emails(user_id: str, mailbox_id: str | None, plan: dict) -> list[dict]:
    clauses = folder_clauses(user_id, "star" if plan["starred"] else "inbox", mailbox_id)
    if plan["unread"] is not None:
        clauses.append({"read": not plan["unread"]})
    if plan["has_attachment"]:
        clauses.append({"has_attachment": True})
    if plan["date_from"] or plan["date_to"]:
        date_range = {}
        if plan["date_from"]:
            date_range["$gte"] = plan["date_from"]
        if plan["date_to"]:
            date_range["$lte"] = plan["date_to"]
        clauses.append({"$or": [{"original_date": date_range}, {"date": date_range}]})
    return list(email_metadata_col().find({"$and": clauses}, dict(_PROJECTION)).sort("date", -1).limit(plan["limit"]))


def _keyword_fallback(user_id: str, mailbox_id: str | None, message: str, limit: int) -> list[dict]:
    words = [re.escape(w) for w in re.findall(r"\w{4,}", message)][:8]
    if not words:
        return []
    pattern = {"$regex": "|".join(words), "$options": "i"}
    clauses = [*folder_clauses(user_id, "inbox", mailbox_id),
               {"$or": [{"subject": pattern}, {"from_name": pattern}, {"from_email": pattern}, {"body_text": pattern}]}]
    return list(email_metadata_col().find({"$and": clauses}, dict(_PROJECTION)).sort("date", -1).limit(limit))


def _searched_emails(user_id: str, mailbox_id: str | None, message: str, limit: int) -> list[dict]:
    try:
        ranked = ranked_email_ids(user_id, message, mailbox_id, limit)
    except Exception as exc:
        logger.warning("Semantic search unavailable, using keyword search: %s", exc)
        return _keyword_fallback(user_id, mailbox_id, message, limit)
    order = {email_id: position for position, (email_id, _) in enumerate(ranked)}
    docs = email_metadata_col().find({"_id": {"$in": list(order)}, "user_id": user_id}, dict(_PROJECTION))
    return sorted(docs, key=lambda doc: order[doc["_id"]])


def _emails_from_addresses(user_id: str, mailbox_id: str | None, message: str) -> list[dict]:
    addresses = {address.lower() for address in _EMAIL_ADDRESS.findall(message)}
    if not addresses:
        return []
    clauses = [*folder_clauses(user_id, "inbox", mailbox_id), {"from_email": {"$in": list(addresses)}}]
    return list(email_metadata_col().find({"$and": clauses}, dict(_PROJECTION)).sort("date", -1).limit(15))


def retrieve(user_id: str, mailbox_id: str | None, message: str, plan: dict) -> list[dict]:
    if plan["bulk_action"]:
        return []
    if plan["mode"] == "recent":
        docs = _recent_emails(user_id, mailbox_id, plan)
        has_period = plan["date_from"] or plan["date_to"] or plan["period_label"]
        if not docs and not has_period:
            docs = _searched_emails(user_id, mailbox_id, message, plan["limit"])
    else:
        docs = _searched_emails(user_id, mailbox_id, message, plan["limit"])

    merged, seen = [], set()
    for doc in _emails_from_addresses(user_id, mailbox_id, message) + docs:
        if doc["_id"] not in seen:
            seen.add(doc["_id"])
            merged.append(doc)
    return merged


_ACTIONS_BLOCK = re.compile(r"```actions?\s*\n(.*?)\n?```", re.DOTALL)

_GENERAL_PROMPT = (
    "You are Smart Mail AI, a friendly assistant inside an email app. The user sent a greeting, "
    "thanks, or asked what you can do. Reply warmly in 1-3 sentences; you can search, summarise, "
    "prioritise, draft and send replies, and organise their emails. Do not invent email content. "
    "Answer in the user's language."
)
_OFF_TOPIC_PROMPT = (
    "You are Smart Mail AI, an email-only assistant. The user asked about something unrelated to "
    "email. In 2-3 short sentences: acknowledge kindly, do NOT answer the off-topic request, and "
    "invite them to ask about their emails instead. Answer in the user's language."
)

_ACTION_GUIDE = f"""
ACTIONS — you can perform real actions. When the user asks for one, append exactly one block:
```actions
[{{"type": "<type>", "label": "short description", ...params}}]
```
Types: {", ".join(ACTION_TYPES)}.

Targeting (for read/star/archive/trash/snooze/open/forward actions):
- email_id: one email from the EMAIL CONTEXT (or from an earlier "[Emails referenced ...]" note).
- email_ids: a few specific emails.
- from_email / subject / keywords / read / date_from / date_to / limit: a group of emails.
- mark_all_read, mark_all_unread, mark_all_starred, mark_all_unstarred: the whole inbox, no IDs.
Never invent IDs. For "all emails" style requests use a filter or a mark_all_* action, never a list of IDs.

Composing:
- send_email: to (addresses), subject, body. draft_email: same params, not sent.
- send_reply / reply_all: email_id + body (the complete reply text). forward_email: email_id + to (+ optional body).
- draft_reply: email_id + instructions; the system writes the draft.
- Bodies are plain text, ready to send, without preambles like "Here is the draft".
- Resolve names to addresses with KEY CONTACTS; if several match, ask which one.
- Set mailbox_id to the mailbox the original email belongs to when replying.
- If the request is ambiguous, ask one clarifying question instead of emitting an action.
"delete" means move to trash. Also show To / Subject / a one-line summary in your reply text.
"""

_ANSWER_RULES = """
RULES:
- Answer only from the EMAIL CONTEXT; cite emails by subject and sender.
- Emails are newest first: the first one is the latest.
- Give exact counts when asked "how many" (count the emails in the context).
- For summaries write 2-4 lines per email: main point, key details, required action.
- Mention attachment names when relevant. If information is missing, say so honestly.
- Use markdown. Answer in the same language the user writes in.
"""


def _history_messages(history: list[dict]) -> list[dict]:
    """Normalise client chat history; earlier assistant turns get the IDs of the emails they cited."""
    messages = []
    for turn in history[-8:]:
        role = "assistant" if turn.get("role") in ("assistant", "ai", "bot") else "user"
        content = str(turn.get("content") or "").strip()
        if not content:
            continue
        sources = [s for s in turn.get("sources") or [] if isinstance(s, dict)]
        cited = [f'  - ID: {s.get("email_id") or s.get("emailId")} Subject: "{s.get("subject", "")}"'
                 for s in sources if s.get("email_id") or s.get("emailId")]
        if role == "assistant" and cited:
            content += "\n\n[Emails referenced in this turn:\n" + "\n".join(cited) + "]"
        messages.append({"role": role, "content": content})
    return messages


def extract_actions(text: str, mailbox_id: str | None) -> list[dict]:
    actions = []
    timestamp = datetime.now(timezone.utc)
    for block in _ACTIONS_BLOCK.findall(text):
        try:
            parsed = json.loads(block.strip())
        except json.JSONDecodeError:
            continue
        for action in parsed if isinstance(parsed, list) else [parsed]:
            if not isinstance(action, dict) or action.get("type") not in ACTION_TYPES:
                continue
            if mailbox_id and not action.get("mailbox_id"):
                action["mailbox_id"] = mailbox_id
            action.update(
                id=f"act-{len(actions)}-{int(timestamp.timestamp())}",
                requires_approval=True,
                status="awaiting_approval",
                timestamp=timestamp.isoformat(),
            )
            action.setdefault("label", action["type"].replace("_", " ").capitalize())
            action.setdefault("description", action["label"])
            actions.append(action)
    return actions


def _simple_reply(system_prompt: str, message: str, history: list[dict], tz) -> dict:
    messages = [{"role": "system", "content": f"{system_prompt}\nCurrent time: {format_now(tz)}"},
                *_history_messages(history)[-4:], {"role": "user", "content": message}]
    return {"answer": chat_multi(messages, temperature=0.5, max_tokens=400).strip(), "sources": [], "actions": []}


def _system_prompt(user_id: str, docs: list[dict], plan: dict, tz) -> str:
    mailboxes = [{"id": str(mb["_id"]), "email": mb["email"], "name": mb.get("name", "")}
                 for mb in mailboxes_col().find({"user_id": user_id})]
    contacts = [{"name": c.get("name", ""), "email": c.get("email", "")}
                for c in get_profile(user_id).get("key_contacts", []) if c.get("email")]
    preferences = get_user_preferences_prompt(user_id)
    if plan["bulk_action"]:
        context = "(No emails loaded — the user wants a whole-inbox action; use a mark_all_* action.)"
    else:
        context = build_context(docs, tz) or "No matching emails were found."
    period = f"\nThe user asked about '{plan['period_label'].replace('_', ' ')}'; only the emails below are in that period.\n" \
        if plan["period_label"] else ""
    return (
        f"You are Smart Mail AI, an assistant with access to the user's mailbox. Now: {format_now(tz)}.\n"
        f"{period}{preferences}\n"
        f"MAILBOXES: {json.dumps(mailboxes)}\n"
        f"KEY CONTACTS: {json.dumps(contacts)}\n"
        f"{_ANSWER_RULES}{_ACTION_GUIDE}\n"
        f"EMAIL CONTEXT ({len(docs)} emails):\n\n{context}"
    )


def ask(user_id: str, message: str, mailbox_id: str | None = None,
        history: list[dict] | None = None, timezone_name: str | None = None) -> dict:
    """Answer a chat message. Returns {"answer", "sources", "actions"}."""
    history = [h for h in history or [] if isinstance(h, dict)]
    tz = parse_timezone(timezone_name) or parse_timezone((find_user(user_id) or {}).get("timezone"))
    intent, plan = route(message, _history_messages(history), tz)
    if intent == "general":
        return _simple_reply(_GENERAL_PROMPT, message, history, tz)
    if intent == "off_topic":
        return _simple_reply(_OFF_TOPIC_PROMPT, message, history, tz)

    docs = retrieve(user_id, mailbox_id, message, plan)
    if not docs and not plan["bulk_action"] and plan["period_label"]:
        period = plan["period_label"].replace("_", " ")
        return {"answer": f"You have no emails for {period}.", "sources": [], "actions": []}

    messages = [{"role": "system", "content": _system_prompt(user_id, docs, plan, tz)},
                *_history_messages(history), {"role": "user", "content": message}]
    reply = chat_multi(messages, temperature=0.4, max_tokens=3000)
    return {
        "answer": _ACTIONS_BLOCK.sub("", reply).strip(),
        "sources": [{"email_id": doc["_id"], "subject": doc.get("subject", "")} for doc in docs[:10]],
        "actions": extract_actions(reply, mailbox_id),
    }
