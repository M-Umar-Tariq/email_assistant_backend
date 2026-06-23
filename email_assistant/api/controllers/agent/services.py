import json
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone

from database.db import email_metadata_col, mailboxes_col
from api.utils.llm import chat_multi
from api.utils.qdrant_helpers import get_email_content
from api.controllers.ai.services import (
    _orchestrate_query,
    _default_retrieval_plan,
    _answer_general_query,
    _answer_off_topic_query,
    fetch_emails_with_senders,
    build_email_context_blocks,
    build_retrieval_filter_note,
    _format_now,
    _parse_tz,
    _extract_actions,
    _clean_response,
)
from api.controllers.settings.services import get_user_preferences_prompt
from .profile import get_profile
from .executor import execute_action


# ── In-memory cache ───────────────────────────────────────────────────────────

_CACHE: dict = {}
_TTL_PROFILE = 60
_TTL_MAILBOXES = 30
_TTL_PREFS = 60


def _cached(key: str, ttl: int, fn):
    now = time.time()
    entry = _CACHE.get(key)
    if entry and (now - entry["ts"]) < ttl:
        return entry["val"]
    val = fn()
    _CACHE[key] = {"val": val, "ts": now}
    return val


def invalidate_user_cache(user_id: str) -> None:
    for k in list(_CACHE.keys()):
        if k.endswith(f":{user_id}"):
            _CACHE.pop(k, None)


# ── Agent system prompt ─────────────────────────────────────────────────────────

def _load_rag_for_agent(
    user_id: str,
    message: str,
    mailbox_id: str | None,
    plan: dict,
    tz,
):
    if plan.get("action_only"):
        return [], [], None, plan
    return fetch_emails_with_senders(user_id, message, mailbox_id, plan, tz)


_AGENT_ACTION_GUIDE = (
    "ACTIONS — when needed, append a JSON block after your reply text.\n"
    "```actions\n"
    '[{"type":"mark_read","from_email":"x@y.com","label":"Mark all from X as read",'
    '"requires_approval":true}]\n'
    "```\n"
    "TARGETING: For one email use email_id. For bulk by sender use from_email. "
    "You can also use subject, keywords, folder, mailbox_id, label_name, read, date_from/date_to "
    "to match multiple emails. Never list many individual email_ids — use a filter.\n\n"
    "SENDER LOOKUPS: When the user references an email address (e.g. "
    "'delete all emails from x@y.com'), the backend will exactly match "
    "that address against the inbox. ALWAYS emit the action with "
    "from_email set to the mentioned address — even if RELEVANT EMAILS "
    "above doesn't obviously show a match.\n\n"
    "Types: read_emails, open_email, open_latest_email, search_emails, "
    "send_email, draft_email, draft_reply, send_reply, reply_all, forward_email, "
    "trash_email, move_to_trash, archive_email, delete_email, "
    "mark_read, mark_unread, mark_all_read, mark_all_unread, "
    "star_email, unstar_email, mark_all_starred, mark_all_unstarred, "
    "snooze_email, send_whatsapp (to, body).\n"
    "Always set requires_approval=true for EVERY action.\n\n"
    "RULES:\n"
    "1. BREVITY: 1-3 sentences for simple queries. Up to 5 for email summaries.\n"
    "2. User input may have typos — infer names, emails, and intent from context and KEY CONTACTS.\n"
    "3. If multiple contacts share a name, ask the user to pick.\n"
    "4. Before sending, confirm: from which mailbox, to whom, about what.\n"
    "5. Respond in the same language the user writes in.\n"
    "6. SCOPE: email assistant only. Gently redirect off-topic questions.\n"
    "7. Use send_reply for replies, reply_all for reply-all, send_email for new messages.\n"
    "8. REPLY SAFETY: send_reply/reply_all target the original sender. Always include email_id "
    "from RELEVANT EMAILS. Never target a reply with only keywords or subject.\n"
    "9. delete_email and trash_email both mean move to trash, not permanent delete.\n"
    "10. mark_all_read vs mark_all_unread — do not confuse them.\n"
    "11. For 'all from sender X', use from_email. For 'all inbox', use mark_all_read/mark_all_unread.\n"
    "12. STARRING IS SUPPORTED. For 'star all' / 'unstar all' use mark_all_starred / "
    "mark_all_unstarred — never list individual email_ids."
)


def _build_agent_messages(
    user_id: str,
    message: str,
    conversation_history: list | None,
    mailbox_id: str | None,
    retrieval_plan: dict,
    user_tz: str | None = None,
) -> tuple[list[dict], int, list[dict]]:
    tz = _parse_tz(user_tz)
    plan = retrieval_plan or _default_retrieval_plan()

    with ThreadPoolExecutor(max_workers=4) as pool:
        profile_f = pool.submit(
            _cached, f"profile:{user_id}", _TTL_PROFILE, lambda: get_profile(user_id)
        )
        mailboxes_f = pool.submit(
            _cached, f"mboxes:{user_id}", _TTL_MAILBOXES,
            lambda: list(mailboxes_col().find({"user_id": user_id})),
        )
        prefs_f = pool.submit(
            _cached, f"prefs:{user_id}", _TTL_PREFS,
            lambda: get_user_preferences_prompt(user_id),
        )
        rag_f = pool.submit(
            _load_rag_for_agent,
            user_id, message, mailbox_id, plan, tz,
        )
        profile = profile_f.result()
        mbox_docs = mailboxes_f.result()
        user_prefs = prefs_f.result()
        contents, metas, time_label, plan = rag_f.result()

    email_context, sources = "", []
    if contents:
        email_context, sources, _ = build_email_context_blocks(
            contents,
            metas,
            tz,
            compact_only=plan.get("compact_blocks_only", False),
            compact_threshold=10,
            attachment_focus=plan.get("attachments_only", False),
            thread_focus=plan.get("expand_thread", False),
        )

    mailbox_info = [
        {"id": str(mb["_id"]), "email": mb["email"], "name": mb["name"]}
        for mb in mbox_docs
    ]
    contacts_lookup = [
        {"name": c.get("name", ""), "email": c.get("email", "")}
        for c in profile.get("key_contacts", [])
        if c.get("email")
    ]
    prefs_block = f"\n{user_prefs}\n\n" if user_prefs else ""
    filter_note = build_retrieval_filter_note(time_label, plan, len(contents))

    system_prompt = (
        f"You are an AI email assistant for Smart Mail. Today is {_format_now(user_tz)}.\n"
        "Help the user manage email via natural conversation. Be clear, warm, and concise.\n\n"
        f"USER PROFILE:\n{_format_profile(profile)}\n\n"
        f"{prefs_block}"
        f"MAILBOXES:\n{json.dumps(mailbox_info, default=str)}\n\n"
        f"KEY CONTACTS:\n{json.dumps(contacts_lookup, default=str)}\n\n"
        f"{filter_note}"
        f"RELEVANT EMAILS:\n{email_context or 'None found.'}\n\n"
        f"{_AGENT_ACTION_GUIDE}"
    )

    messages: list[dict] = [{"role": "system", "content": system_prompt}]
    if conversation_history:
        for m in conversation_history[-8:]:
            messages.append({"role": m.get("role", "user"), "content": m.get("content", "")})
    messages.append({"role": "user", "content": message})

    return messages, 800 if contents else 250, sources[:10]


def agent_chat(
    user_id: str,
    message: str,
    conversation_history: list | None = None,
    mailbox_id: str | None = None,
    user_tz: str | None = None,
) -> dict:
    intent, retrieval_plan = _orchestrate_query(message, conversation_history, user_tz)
    if intent == "general":
        result = _answer_general_query(message, conversation_history, user_tz)
        return {"content": result["answer"], "actions": [], "sources": []}
    if intent == "off_topic":
        result = _answer_off_topic_query(message, conversation_history, user_tz)
        return {"content": result["answer"], "actions": [], "sources": []}

    messages, max_out, sources = _build_agent_messages(
        user_id, message, conversation_history, mailbox_id,
        retrieval_plan or _default_retrieval_plan(), user_tz,
    )
    response_text = chat_multi(messages, temperature=0.6, max_tokens=max_out)
    return {
        "content": _clean_response(response_text),
        "actions": _extract_actions(response_text, mailbox_id=mailbox_id),
        "sources": sources,
    }


# ── Proactive suggestions ────────────────────────────────────────────────────

def get_suggestions(user_id: str) -> list[dict]:
    suggestions: list[dict] = []
    unread_docs = list(
        email_metadata_col()
        .find({"user_id": user_id, "read": False, "archived": False, "trashed": False})
        .sort("date", -1)
        .limit(20)
    )
    for doc in unread_docs:
        eid = str(doc["_id"])
        content = get_email_content(eid, user_id)
        if content and content.get("priority") == "high":
            if not any(s["id"] == eid for s in suggestions):
                suggestions.append({
                    "id": eid,
                    "title": f"Urgent from {content.get('from_name', '')}",
                    "description": content.get("subject", ""),
                    "urgency": "high",
                    "action_label": "View & Respond",
                    "type": "view",
                    "email_id": eid,
                })
        if len(suggestions) >= 6:
            break

    unread_count = email_metadata_col().count_documents({
        "user_id": user_id, "read": False, "archived": False, "trashed": False,
    })
    if unread_count > 10:
        suggestions.append({
            "id": "triage",
            "title": f"{unread_count} unread emails",
            "description": "Ask me to summarize or prioritize your inbox.",
            "urgency": "medium",
            "action_label": "Prioritize Inbox",
            "type": "chat",
        })
    return suggestions[:6]


# ── Action approve / reject ───────────────────────────────────────────────────

def approve_and_execute(user_id: str, action_data: dict) -> dict:
    return execute_action(user_id, action_data)


def reject_action(action_id: str) -> dict:
    return {"id": action_id, "status": "rejected"}


# ── Profile pass-through ─────────────────────────────────────────────────────

def get_user_profile(user_id: str, mailbox_id: str | None = None) -> dict:
    return get_profile(user_id, mailbox_id=mailbox_id)


def build_user_profile(user_id: str, mailbox_id: str | None = None) -> dict:
    return get_profile(user_id, mailbox_id=mailbox_id, force_rebuild=True)


# ── Internal helpers ──────────────────────────────────────────────────────────

def _format_profile(profile: dict) -> str:
    parts: list[str] = []

    style = profile.get("communication_style", {})
    if style and style.get("tone") != "Not enough data yet":
        parts.append(
            f"Communication: {style.get('tone', '')} | "
            f"Formality: {style.get('formality', '')} | "
            f"Length: {style.get('avg_length', '')}"
        )

    contacts = profile.get("key_contacts", [])
    if contacts:
        lines = [
            f"  - {c.get('name', '')} <{c.get('email', '')}> "
            f"({c.get('relationship', '')}, {c.get('interaction_frequency', '')})"
            for c in contacts[:10]
        ]
        parts.append("Key contacts:\n" + "\n".join(lines))

    topics = profile.get("topics_and_interests", [])
    if topics:
        parts.append(f"Topics: {', '.join(topics[:8])}")

    traits = profile.get("personality_traits", [])
    if traits:
        parts.append(f"Traits: {', '.join(traits)}")

    patterns = profile.get("work_patterns", {})
    if patterns and patterns.get("peak_hours") != "Not enough data":
        parts.append(
            f"Work: Peak hours: {patterns.get('peak_hours', '')} | "
            f"Priorities: {patterns.get('priorities', '')}"
        )

    prefs = profile.get("response_preferences", {})
    if prefs and prefs.get("urgency_handling") != "Not enough data":
        parts.append(
            f"Urgency: {prefs.get('urgency_handling', '')} | "
            f"Delegation: {prefs.get('delegation_style', '')}"
        )

    return "\n".join(parts) if parts else "No profile data yet — will learn as more emails come in."
