"""
AI assistant: LLM orchestrator routes queries and plans retrieval;
content from Qdrant + MongoDB.
"""

import json
import re
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from zoneinfo import ZoneInfo

from django.conf import settings
from qdrant_client.models import Filter, FieldCondition, MatchValue

from database.db import get_qdrant, email_metadata_col, mailboxes_col
from api.utils.embedding import embed_text
from api.utils.rerank import rerank
from api.utils.llm import chat, chat_multi, chat_with_images, chat_json
from api.utils.qdrant_helpers import (
    get_email_content,
    get_email_ids_by_sender,
    get_emails_content_batch,
)

FULL_EMAIL_CUTOFF = 35
_EMAIL_ADDR_RE = re.compile(r"[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}")


# ── Shared helpers ────────────────────────────────────────────────────────────

def _parse_tz(user_tz: str | None) -> ZoneInfo | None:
    if not user_tz:
        return None
    try:
        return ZoneInfo(user_tz)
    except Exception:
        return None


def _format_now(user_tz: str | None) -> str:
    now = datetime.now(timezone.utc)
    tz = _parse_tz(user_tz)
    if tz:
        return now.astimezone(tz).strftime(f"%A, %B %d, %Y %H:%M ({user_tz})")
    return now.strftime("%A, %B %d, %Y %H:%M UTC")


def _content_from_meta(m: dict) -> dict:
    eid = str(m["_id"])
    date_val = m.get("date")
    date_str = date_val.isoformat() if isinstance(date_val, datetime) else str(date_val or "")
    return {
        "email_id": eid,
        "subject": m.get("subject", ""),
        "from_name": m.get("from_name", ""),
        "from_email": m.get("from_email", ""),
        "to": m.get("to", []),
        "date": date_str,
        "preview": m.get("preview", ""),
        "has_attachment": bool(m.get("has_attachment", False)),
        "priority": m.get("priority", "medium"),
        "body_chunk": m.get("preview", ""),
        "attachment_text": "",
    }


def _extract_sender_emails(text: str) -> list[str]:
    seen: set[str] = set()
    ordered: list[str] = []
    for raw in _EMAIL_ADDR_RE.findall(text or ""):
        addr = raw.strip().lower()
        if addr and addr not in seen:
            seen.add(addr)
            ordered.append(addr)
    return ordered


def merge_email_lists(
    primary_contents: list[dict],
    primary_metas: list[dict],
    extra_contents: list[dict],
    extra_metas: list[dict],
) -> tuple[list[dict], list[dict]]:
    seen = {c.get("email_id") for c in primary_contents if c.get("email_id")}
    contents = list(primary_contents)
    metas = list(primary_metas)
    for c, m in zip(extra_contents, extra_metas):
        eid = c.get("email_id")
        if eid and eid in seen:
            continue
        contents.append(c)
        metas.append(m)
        if eid:
            seen.add(eid)
    return contents, metas


def build_email_context_blocks(
    contents: list[dict],
    metas: list[dict],
    tz: ZoneInfo | None = None,
    *,
    compact_only: bool = False,
    compact_threshold: int = FULL_EMAIL_CUTOFF,
    attachment_focus: bool = False,
    thread_focus: bool = False,
) -> tuple[str, list[dict], bool]:
    use_compact = (
        (compact_only or len(contents) > compact_threshold)
        and not attachment_focus
        and not thread_focus
    )
    blocks: list[str] = []
    sources: list[dict] = []
    for i, (c, m) in enumerate(zip(contents, metas)):
        if use_compact or (len(contents) > compact_threshold and i >= compact_threshold):
            blocks.append(_build_email_block_compact(c, m, tz))
        else:
            blocks.append(_build_email_block_full(c, m, tz))
        sources.append({"email_id": c.get("email_id", ""), "subject": c.get("subject", "")})
    separator = "\n\n" if use_compact else "\n\n━━━━━━━━━━━━━━━━━━━━\n\n"
    return separator.join(blocks), sources, use_compact


def build_retrieval_filter_note(
    time_label: str | None,
    plan: dict,
    count: int,
) -> str:
    if time_label:
        period = time_label.replace("_", " ")
        return (
            f"FILTER ACTIVE — The user asked about '{period}'. "
            f"The {count} email(s) below are ALL emails found in that period. "
            "Base your answer ONLY on these emails. "
            "If the list is empty, say no emails were received in that period.\n\n"
        )
    if plan.get("read_filter") is False:
        return (
            f"FILTER ACTIVE — Showing unread emails only ({count} found). "
            "Base your answer on these unread emails.\n\n"
        )
    if plan.get("starred_filter") is True:
        return (
            f"FILTER ACTIVE — Showing starred emails only ({count} found). "
            "Base your answer on these starred emails.\n\n"
        )
    return ""


def history_to_messages(
    history: list | None,
    max_turns: int = 8,
    *,
    inject_source_hints: bool = False,
) -> list[dict]:
    messages: list[dict] = []
    if not history:
        return messages
    for m in history[-max_turns:]:
        raw_role = (m.get("role") or "user").lower()
        role = "assistant" if raw_role in ("assistant", "ai", "bot") else "user"
        content = (m.get("content") or "").strip()
        if not content:
            continue
        if inject_source_hints and role == "assistant":
            hint_lines = []
            for s in m.get("sources") or []:
                if not isinstance(s, dict):
                    continue
                eid = s.get("email_id") or s.get("emailId") or ""
                subj = s.get("subject") or ""
                if eid:
                    hint_lines.append(f'  - ID: {eid}  Subject: "{subj}"')
            if hint_lines:
                content += (
                    "\n\n[Emails referenced in this turn — use these exact IDs "
                    "when the user follows up with pronouns like 'it', 'this', "
                    "'that', 'these', or 'yeh/woh/ye wala':\n"
                    + "\n".join(hint_lines)
                    + "]"
                )
        messages.append({"role": role, "content": content})
    return messages


# ── LLM orchestrator (intent + email retrieval plan) ─────────────────────────

def _format_history_snippet(history: list | None, max_turns: int = 4) -> str:
    if not history:
        return ""
    lines: list[str] = []
    for m in history[-max_turns:]:
        role = (m.get("role") or "user").lower()
        label = "Assistant" if role in ("assistant", "ai", "bot") else "User"
        content = (m.get("content") or "").strip()
        if content:
            lines.append(f"{label}: {content[:400]}")
    return "\n".join(lines)


def _default_retrieval_plan() -> dict:
    return {
        "retrieval_mode": "semantic_search",
        "email_limit": 20,
        "vector_chunk_limit": 120,
        "vector_rerank_cap": 70,
        "attachments_only": False,
        "expand_thread": False,
        "compact_blocks_only": False,
        "read_filter": None,
        "starred_filter": None,
        "time_period_label": None,
        "date_from_utc": None,
        "date_to_utc": None,
        "action_only": False,
    }


_ORCHESTRATOR_SYSTEM_PROMPT = (
    "You are the orchestrator for Smart Mail AI — an email assistant.\n"
    "Analyze the user's LATEST message and return JSON with intent + optional retrieval plan.\n\n"
    "INTENT (pick exactly one):\n"
    "• email_related — mailbox, emails, inbox actions, summaries, counts, send/reply, "
    "follow-ups referring to prior emails (\"mark it read\", \"that one\", \"yeh wala\")\n"
    "• general — ONLY greetings, thanks, goodbye, or \"what can you do\" / who are you\n"
    "• off_topic — anything outside email scope (food, homework, weather, coding trivia, etc.)\n"
    "When unsure: email_related over others; off_topic over general if they want non-email help.\n\n"
    "When intent is email_related, include a retrieval object (otherwise null):\n"
    "• retrieval_mode: \"date_sorted\" | \"semantic_search\" | \"date_then_semantic_fallback\"\n"
    "  - date_sorted: calendar periods (today/yesterday/this week), latest/recent, unread/starred lists\n"
    "  - semantic_search: topic, sender name, subject keywords, content questions\n"
    "  - date_then_semantic_fallback: date_sorted first; semantic only if empty AND no fixed period\n"
    "• email_limit: integer 5-50\n"
    "• vector_chunk_limit: integer 40-200 (semantic modes)\n"
    "• vector_rerank_cap: integer 0-120 (semantic modes)\n"
    "• attachments_only: boolean\n"
    "• expand_thread: boolean (user wants full thread/conversation)\n"
    "• compact_blocks_only: boolean (true for mark read/trash/archive/snooze without reading bodies)\n"
    "• action_only: boolean — TRUE when the user wants a BULK INBOX ACTION, not a search/summary. "
    "Examples: mark all read/unread, star all, unstar all, clear inbox unread, "
    "\"un read all emails\", \"mark everything read\", \"sari emails unread karo\". "
    "When true: skip email search — the executor targets the whole inbox via filters.\n"
    "• read_filter: null | true | false\n"
    "• starred_filter: null | true | false\n"
    "• time_period_label: short label or null (e.g. today, this_week)\n"
    "• date_from_utc: ISO-8601 UTC datetime or null (inclusive)\n"
    "• date_to_utc: ISO-8601 UTC datetime or null (inclusive; null often means until now)\n\n"
    "Use the current UTC and user-local timestamps in the user message to compute date bounds.\n"
    "Return JSON only:\n"
    '{"intent":"...","reason":"...","retrieval":{...}|null}'
)


def _parse_iso_datetime(value) -> datetime | None:
    if not value:
        return None
    try:
        s = str(value).strip().replace("Z", "+00:00")
        dt = datetime.fromisoformat(s)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.astimezone(timezone.utc)
    except (ValueError, TypeError):
        return None


def _normalize_orchestrator_intent(raw: str) -> str:
    intent = (raw or "").strip().lower()
    if intent in ("general", "off_topic", "email_related"):
        return intent
    if "off_topic" in intent or "off-topic" in intent:
        return "off_topic"
    if "general" in intent:
        return "general"
    return "email_related"


def _normalize_retrieval_plan(plan: dict | None) -> dict:
    base = _default_retrieval_plan()
    if not isinstance(plan, dict):
        return base
    mode = str(plan.get("retrieval_mode") or "semantic_search").strip().lower()
    if mode not in ("date_sorted", "semantic_search", "date_then_semantic_fallback"):
        if "date" in mode:
            mode = "date_sorted"
        elif "semantic" in mode or "vector" in mode:
            mode = "semantic_search"
        else:
            mode = "semantic_search"
    base["retrieval_mode"] = mode
    try:
        base["email_limit"] = max(5, min(50, int(plan.get("email_limit", 20))))
    except (TypeError, ValueError):
        pass
    try:
        base["vector_chunk_limit"] = max(30, min(200, int(plan.get("vector_chunk_limit", 120))))
    except (TypeError, ValueError):
        pass
    try:
        base["vector_rerank_cap"] = max(0, min(120, int(plan.get("vector_rerank_cap", 70))))
    except (TypeError, ValueError):
        pass
    for key in ("attachments_only", "expand_thread", "compact_blocks_only", "action_only"):
        if key in plan:
            base[key] = bool(plan[key])
    for key in ("read_filter", "starred_filter"):
        val = plan.get(key)
        if val is True or val is False:
            base[key] = val
    label = plan.get("time_period_label") or plan.get("period_label")
    if label:
        base["time_period_label"] = str(label).strip()
    base["date_from_utc"] = plan.get("date_from_utc")
    base["date_to_utc"] = plan.get("date_to_utc")
    return base


def _orchestrate_query(
    query: str,
    history: list | None = None,
    user_tz: str | None = None,
) -> tuple[str, dict | None]:
    """LLM decides intent and (for email) how to retrieve messages."""
    q = (query or "").strip()
    if not q:
        return "general", None

    now_utc = datetime.now(timezone.utc)
    tz = _parse_tz(user_tz)
    now_local = now_utc.astimezone(tz) if tz else now_utc

    parts = [
        f"Current UTC: {now_utc.isoformat()}",
        f"User local time: {now_local.isoformat()}",
        f"User timezone: {user_tz or 'UTC'}",
    ]
    history_block = _format_history_snippet(history)
    if history_block:
        parts.append(f"Recent conversation:\n{history_block}")
    parts.append(f"Latest user message:\n{q}")

    try:
        parsed = chat_json(
            _ORCHESTRATOR_SYSTEM_PROMPT,
            "\n\n".join(parts),
            temperature=0,
            max_tokens=400,
        )
        intent = _normalize_orchestrator_intent(str(parsed.get("intent", "")))
        retrieval = None
        if intent == "email_related":
            retrieval = _normalize_retrieval_plan(parsed.get("retrieval"))
        return intent, retrieval
    except Exception:
        return "email_related", _default_retrieval_plan()


def _fetch_emails_semantic(
    user_id: str,
    query: str,
    mailbox_id: str | None,
    plan: dict,
    attachments_only: bool,
) -> tuple[list[dict], list[dict]]:
    limit = plan["email_limit"]
    contents, metas = _fetch_emails_by_vector(
        user_id,
        query,
        mailbox_id=mailbox_id,
        limit=limit,
        search_chunk_limit=plan["vector_chunk_limit"],
        rerank_cap=plan["vector_rerank_cap"],
        has_attachment_only=attachments_only,
    )
    if attachments_only and not contents:
        contents, metas = _fetch_emails_by_vector(
            user_id,
            query,
            mailbox_id=mailbox_id,
            limit=limit,
            search_chunk_limit=plan["vector_chunk_limit"],
            rerank_cap=plan["vector_rerank_cap"],
            has_attachment_only=False,
        )
    return contents, metas


def _fetch_by_date_plan(
    user_id: str,
    mailbox_id: str | None,
    plan: dict,
    start_dt: datetime | None,
    end_dt: datetime | None,
) -> tuple[list[dict], list[dict]]:
    common = dict(
        read_filter=plan["read_filter"],
        starred_filter=plan["starred_filter"],
    )
    contents, metas = _fetch_emails_by_date(
        user_id, start_dt, end_dt, mailbox_id, plan["email_limit"],
        has_attachment_only=plan["attachments_only"], **common,
    )
    if plan["attachments_only"] and not contents:
        contents, metas = _fetch_emails_by_date(
            user_id, start_dt, end_dt, mailbox_id, plan["email_limit"],
            has_attachment_only=False, **common,
        )
    return contents, metas


def retrieve_emails_for_query(
    user_id: str,
    query: str,
    mailbox_id: str | None,
    plan: dict,
    tz: ZoneInfo | None,
) -> tuple[list[dict], list[dict], str | None, dict]:
    """Execute the LLM retrieval plan against MongoDB + Qdrant."""
    plan = _normalize_retrieval_plan(plan)
    start_dt = _parse_iso_datetime(plan.get("date_from_utc"))
    end_dt = _parse_iso_datetime(plan.get("date_to_utc"))
    time_label = (plan.get("time_period_label") or "").strip() or None
    has_fixed_period = bool(time_label or start_dt or end_dt)

    if plan["retrieval_mode"] in ("date_sorted", "date_then_semantic_fallback"):
        contents, metas = _fetch_by_date_plan(user_id, mailbox_id, plan, start_dt, end_dt)
        if (
            not contents
            and plan["retrieval_mode"] == "date_then_semantic_fallback"
            and not has_fixed_period
        ):
            contents, metas = _fetch_emails_semantic(
                user_id, query, mailbox_id, plan, plan["attachments_only"]
            )
    else:
        contents, metas = _fetch_emails_semantic(
            user_id, query, mailbox_id, plan, plan["attachments_only"]
        )

    if plan["expand_thread"] and contents:
        contents, metas = _expand_to_primary_thread(
            user_id=user_id,
            mailbox_id=mailbox_id,
            contents=contents,
            metas=metas,
            max_emails=30,
        )

    return contents, metas, time_label, plan


def _fetch_emails_by_sender_addrs(
    user_id: str,
    addrs: list[str],
    mailbox_id: str | None,
    per_sender_limit: int = 15,
) -> tuple[list[dict], list[dict]]:
    if not addrs:
        return [], []

    all_ids: list[str] = []
    seen_ids: set[str] = set()
    for addr in addrs:
        for eid in get_email_ids_by_sender(user_id, addr, mailbox_id)[:per_sender_limit]:
            if eid and eid not in seen_ids:
                seen_ids.add(eid)
                all_ids.append(eid)
    if not all_ids:
        return [], []

    content_map = get_emails_content_batch(all_ids, user_id)
    metas_by_id = {
        str(m["_id"]): m
        for m in email_metadata_col().find(
            {"_id": {"$in": all_ids}, "user_id": user_id, "archived": False, "trashed": False}
        )
    }
    contents, metas = [], []
    for eid in all_ids:
        c, m = content_map.get(eid), metas_by_id.get(eid)
        if c and m:
            contents.append(c)
            metas.append(m)
    return contents, metas


def fetch_emails_with_senders(
    user_id: str,
    query: str,
    mailbox_id: str | None,
    plan: dict,
    tz: ZoneInfo | None,
) -> tuple[list[dict], list[dict], str | None, dict]:
    """Parallel sender-address lookup + orchestrator-planned retrieval."""
    sender_addrs = _extract_sender_emails(query)
    plan = plan or _default_retrieval_plan()

    with ThreadPoolExecutor(max_workers=2) as pool:
        sender_f = (
            pool.submit(_fetch_emails_by_sender_addrs, user_id, sender_addrs, mailbox_id)
            if sender_addrs else None
        )
        retrieve_f = pool.submit(
            retrieve_emails_for_query, user_id, query, mailbox_id, plan, tz
        )
        sender_contents, sender_metas = sender_f.result() if sender_f else ([], [])
        contents, metas, time_label, final_plan = retrieve_f.result()

    contents, metas = merge_email_lists(sender_contents, sender_metas, contents, metas)
    return contents, metas, time_label, final_plan


# ── Context building ──────────────────────────────────────────────────────────

def _format_date(meta: dict | None, content: dict, tz: ZoneInfo | None = None) -> str:
    """Return a human-readable date string using MongoDB date (same source as inbox).
    Falls back to Qdrant ISO string if MongoDB date is unavailable."""
    dt = None
    if meta:
        dt = meta.get("original_date") or meta.get("date")
    if dt and isinstance(dt, datetime):
        if not dt.tzinfo:
            dt = dt.replace(tzinfo=timezone.utc)
        if tz:
            dt = dt.astimezone(tz)
        return dt.strftime("%B %d, %Y %I:%M %p")
    date_str = content.get("date", "")
    if date_str:
        try:
            dt = datetime.fromisoformat(str(date_str).replace("Z", "+00:00"))
            if tz:
                dt = dt.astimezone(tz)
            return dt.strftime("%B %d, %Y %I:%M %p")
        except (ValueError, TypeError):
            return date_str
    return "unknown"


def _build_thread_context(meta: dict) -> str:
    """Build a chronological conversation thread from thread_replies and sent_replies."""
    thread_replies = meta.get("thread_replies") or []
    sent_replies = meta.get("sent_replies") or []
    if not thread_replies and not sent_replies:
        return ""

    messages = []
    for r in thread_replies:
        messages.append({
            "direction": "received",
            "from_name": r.get("from_name", ""),
            "from_email": r.get("from_email", ""),
            "date": r.get("date", ""),
            "body": r.get("body", ""),
        })
    for r in sent_replies:
        to_list = r.get("to", [])
        to_str = ", ".join(t.get("email", "") if isinstance(t, dict) else str(t) for t in to_list) if to_list else ""
        messages.append({
            "direction": "sent",
            "from_email": r.get("from_email", ""),
            "to": to_str,
            "date": r.get("date", ""),
            "body": r.get("body", ""),
        })

    messages.sort(key=lambda m: str(m.get("date", "")))

    lines = ["\n--- CONVERSATION THREAD ---"]
    for msg in messages:
        if msg["direction"] == "received":
            lines.append(
                f"\n[Reply from {msg['from_name']} <{msg['from_email']}> on {msg['date']}]\n"
                + (msg["body"][:1500] if len(msg["body"]) > 1500 else msg["body"])
            )
        else:
            lines.append(
                f"\n[Sent by you to {msg['to']} on {msg['date']}]\n"
                + (msg["body"][:1500] if len(msg["body"]) > 1500 else msg["body"])
            )
    return "\n".join(lines)


def _build_email_block_full(content: dict, meta: dict | None, tz: ZoneInfo | None = None) -> str:
    """Rich context block for a single email — used when we have few emails."""
    email_id = content.get("email_id", "")
    parts = [f"**Email: {content.get('subject', '(no subject)')}**"]
    if email_id:
        parts.append(f"ID: {email_id}")
    parts.append(f"From: {content.get('from_name', '')} <{content.get('from_email', '')}>")

    to_list = content.get("to", [])
    if to_list:
        to_str = ", ".join(
            t.get("email", "") if isinstance(t, dict) else str(t) for t in to_list
        )
        parts.append(f"To: {to_str}")

    parts.append(f"Date: {_format_date(meta, content, tz)}")

    tags = []
    if content.get("priority") == "high":
        tags.append("HIGH PRIORITY")
    if content.get("has_attachment"):
        tags.append("HAS ATTACHMENTS")
    if meta:
        if meta.get("starred"):
            tags.append("STARRED")
        if not meta.get("read"):
            tags.append("UNREAD")
        if meta.get("labels"):
            tags.append(f"Labels: {', '.join(meta['labels'])}")
    if tags:
        parts.append(f"[{' | '.join(tags)}]")

    parts.append("")
    body = content.get("body_chunk", "")
    parts.append(body[:2000] if len(body) > 2000 else body)

    att_text = content.get("attachment_text", "")
    if att_text:
        parts.append(f"\n[Attachment content]\n{att_text[:2000]}")

    if meta:
        thread_parts = _build_thread_context(meta)
        if thread_parts:
            parts.append(thread_parts)

    return "\n".join(parts)


def _build_email_block_compact(content: dict, meta: dict | None, tz: ZoneInfo | None = None) -> str:
    """Compact context block — used when we have many emails to fit more in context."""
    email_id = content.get("email_id", "")
    tags = []
    if content.get("priority") == "high":
        tags.append("HIGH")
    if content.get("has_attachment"):
        tags.append("ATT")
    if meta and meta.get("starred"):
        tags.append("★")
    if meta and not meta.get("read"):
        tags.append("UNREAD")
    tag_str = f" [{', '.join(tags)}]" if tags else ""

    id_str = f" (ID: {email_id})" if email_id else ""
    preview = content.get("preview", "") or content.get("body_chunk", "")[:200]
    return (
        f"• **{content.get('subject', '(no subject)')}**{tag_str}{id_str}\n"
        f"  From: {content.get('from_name', '')} <{content.get('from_email', '')}> | "
        f"Date: {_format_date(meta, content, tz)}\n"
        f"  {preview[:300]}"
    )


# ── Date-range retrieval (MongoDB + Qdrant) ──────────────────────────────────

def _fetch_emails_by_date(
    user_id: str,
    start: datetime | None,
    end: datetime | None,
    mailbox_id: str | None = None,
    limit: int = 0,
    read_filter: bool | None = None,
    starred_filter: bool | None = None,
    has_attachment_only: bool = False,
) -> tuple[list[dict], list[dict]]:
    """Fetch emails from MongoDB by date range, then load content from Qdrant.
    Returns (contents, metas) sorted by date descending. limit=0 means no limit.
    Optional read_filter / starred_filter narrow results further."""
    query_filter: dict = {"user_id": user_id, "archived": {"$ne": True}, "trashed": {"$ne": True}}
    if start or end:
        date_filter = {}
        if start:
            date_filter["$gte"] = start
        if end:
            date_filter["$lte"] = end
        query_filter["$or"] = [
            {"original_date": date_filter},
            {"original_date": None, "date": date_filter},
        ]
    if mailbox_id:
        query_filter["mailbox_id"] = mailbox_id
    if read_filter is not None:
        query_filter["read"] = read_filter
    if starred_filter is not None:
        query_filter["starred"] = starred_filter
    if has_attachment_only:
        query_filter["has_attachment"] = True

    cursor = email_metadata_col().find(query_filter).sort("date", -1)
    if limit > 0:
        cursor = cursor.limit(limit)
    metas = list(cursor)
    if not metas:
        return [], []

    email_ids = [str(m["_id"]) for m in metas]
    content_map = get_emails_content_batch(email_ids, user_id)

    contents = []
    matched_metas = []
    for m in metas:
        eid = str(m["_id"])
        c = content_map.get(eid)
        if not c:
            c = _content_from_meta(m)
        contents.append(c)
        matched_metas.append(m)

    return contents, matched_metas


# ── Vector retrieval (Qdrant + rerank) ────────────────────────────────────────

def _fetch_emails_by_vector(
    user_id: str,
    query: str,
    mailbox_id: str | None = None,
    limit: int | None = None,
    *,
    search_chunk_limit: int = 500,
    rerank_cap: int | None = None,
    has_attachment_only: bool = False,
) -> tuple[list[dict], list[dict]]:
    """Vector search + rerank, returns (contents, metas) deduplicated by email. limit=None means no limit.

    search_chunk_limit caps Qdrant hits (default 500 for deep inbox search).
    rerank_cap caps Cohere rerank input; None means rerank all retrieved chunks (slow at scale).
    """
    query_vector = embed_text(query)

    must_filters = [FieldCondition(key="user_id", match=MatchValue(value=user_id))]
    if mailbox_id:
        must_filters.append(FieldCondition(key="mailbox_id", match=MatchValue(value=mailbox_id)))
    if has_attachment_only:
        must_filters.append(FieldCondition(key="has_attachment", match=MatchValue(value=True)))

    qdrant = get_qdrant()
    search_response = qdrant.query_points(
        collection_name=settings.QDRANT_COLLECTION_EMAIL_CHUNKS,
        query=query_vector,
        query_filter=Filter(must=must_filters),
        limit=max(1, min(search_chunk_limit, 500)),
        with_payload=True,
    )
    search_results = search_response.points
    if not search_results:
        return [], []

    documents = [
        f"Subject: {r.payload.get('subject', '')}\n"
        f"From: {r.payload.get('from_name', '')} <{r.payload.get('from_email', '')}>\n"
        f"Date: {r.payload.get('date', '')}\n\n"
        f"{r.payload.get('body_chunk', '')}"
        for r in search_results
    ]

    seen_ids: list[str] = []
    payload_map: dict[str, dict] = {}

    if rerank_cap is not None and rerank_cap <= 0:
        for point in search_results:
            eid = point.payload.get("email_id", "")
            if eid and eid not in payload_map:
                payload_map[eid] = point.payload
                seen_ids.append(eid)
    else:
        rerank_top = len(documents) if rerank_cap is None else min(rerank_cap, len(documents))
        reranked = rerank(query, documents, top_n=max(1, rerank_top))
        for item in reranked:
            point = search_results[item["index"]]
            eid = point.payload.get("email_id", "")
            if eid and eid not in payload_map:
                payload_map[eid] = point.payload
                seen_ids.append(eid)

    top_ids = seen_ids if limit is None else seen_ids[:limit]
    content_map = get_emails_content_batch(top_ids, user_id)

    # Single batch query instead of N find_one() calls — fixes N+1.
    # Skip stale vector entries that no longer exist in MongoDB metadata
    # (prevents AI from generating actions for already-deleted emails).
    metas_by_id = {
        str(m["_id"]): m
        for m in email_metadata_col().find({"_id": {"$in": top_ids}, "user_id": user_id})
    }

    contents = []
    metas = []
    for eid in top_ids:
        meta = metas_by_id.get(eid)
        if not meta:
            continue
        c = content_map.get(eid)
        if not c:
            p = payload_map.get(eid, {})
            c = {
                "email_id": eid,
                "subject": p.get("subject", ""),
                "from_name": p.get("from_name", ""),
                "from_email": p.get("from_email", ""),
                "to": [],
                "date": p.get("date", ""),
                "preview": p.get("preview", ""),
                "body_chunk": p.get("body_chunk", ""),
                "has_attachment": p.get("has_attachment", False),
                "priority": p.get("priority", "medium"),
                "attachment_text": p.get("attachment_text", ""),
            }
        contents.append(c)
        metas.append(meta)

    return contents, metas


def _expand_to_primary_thread(
    user_id: str,
    mailbox_id: str | None,
    contents: list[dict],
    metas: list[dict],
    max_emails: int = 30,
) -> tuple[list[dict], list[dict]]:
    """If we can identify a primary thread_id, replace context with that full thread."""
    if not contents or not metas:
        return contents, metas

    primary = metas[0] if metas else None
    thread_id = (primary or {}).get("thread_id")
    if not thread_id:
        return contents, metas

    q: dict = {
        "user_id": user_id,
        "thread_id": thread_id,
        "archived": {"$ne": True},
        "trashed": {"$ne": True},
    }
    if mailbox_id:
        q["mailbox_id"] = mailbox_id

    thread_metas = list(email_metadata_col().find(q).sort("date", -1).limit(max_emails))
    if not thread_metas:
        return contents, metas

    email_ids = [str(m["_id"]) for m in thread_metas]
    content_map = get_emails_content_batch(email_ids, user_id)
    thread_contents: list[dict] = []
    for m in thread_metas:
        eid = str(m["_id"])
        c = content_map.get(eid)
        if not c:
            c = _content_from_meta(m)
        thread_contents.append(c)
    return thread_contents, thread_metas


# ── General / off-topic responses ─────────────────────────────────────────────

_GENERAL_SYSTEM_PROMPT = (
    "You are Smart Mail AI — a helpful assistant inside an email workspace.\n"
    "The user's message is GENERAL (greeting, thanks, or asking what you can do).\n"
    "Respond warmly and briefly (1-3 sentences).\n"
    "- For greetings/thanks: be friendly; offer to help with their emails.\n"
    "- For \"what can you do\": list email tasks (search, summarize, mark read, reply, etc.).\n"
    "- Do not invent email content or pretend you read their mailbox.\n"
    "- Respond in the same language the user writes in."
)

_OFF_TOPIC_SYSTEM_PROMPT = (
    "You are Smart Mail AI — an email assistant only.\n"
    "The user's message is OFF-TOPIC (not about their inbox or email work).\n\n"
    "STRICT RULES — you MUST follow all of these:\n"
    "1. Show brief empathy or warmth (one short sentence acknowledging their message).\n"
    "2. Do NOT answer their request, solve their problem, or give advice on the off-topic subject.\n"
    "3. Do NOT ask follow-up questions about the off-topic topic (e.g. never ask pizza type, "
    "toppings, delivery address, etc.).\n"
    "4. Gently explain you are built for email — inbox search, summaries, priorities, replies, actions.\n"
    "5. Invite them to ask something about their emails instead.\n"
    "6. Keep the whole reply to 2-4 short sentences maximum.\n"
    "7. Respond in the same language the user writes in.\n\n"
    "Example tone (do not copy verbatim): "
    "\"That sounds nice! I'm only set up to help with your emails though — "
    "want me to check unread mail or summarize today's inbox?\""
)


def _simple_intent_reply(
    query: str,
    history: list | None,
    user_tz: str | None,
    system_prompt: str,
    *,
    temperature: float,
    max_tokens: int,
    history_turns: int = 0,
) -> dict:
    messages: list[dict] = [
        {"role": "system", "content": f"{system_prompt}\n\nCurrent date/time: {_format_now(user_tz)}"}
    ]
    messages.extend(history_to_messages(history, history_turns))
    messages.append({"role": "user", "content": query.strip()})
    answer = chat_multi(messages, temperature=temperature, max_tokens=max_tokens)
    return {"answer": answer.strip(), "sources": [], "actions": []}


def _answer_off_topic_query(
    query: str,
    history: list | None = None,
    user_tz: str | None = None,
) -> dict:
    return _simple_intent_reply(
        query, history, user_tz, _OFF_TOPIC_SYSTEM_PROMPT, temperature=0.3, max_tokens=220
    )


def _answer_general_query(
    query: str,
    history: list | None = None,
    user_tz: str | None = None,
) -> dict:
    return _simple_intent_reply(
        query, history, user_tz, _GENERAL_SYSTEM_PROMPT,
        temperature=0.6, max_tokens=1024, history_turns=6,
    )


# ── Main ask function ─────────────────────────────────────────────────────────

_ASK_INSTRUCTIONS = (
    "\nINSTRUCTIONS:\n"
    "- Answer based ONLY on the email context provided below.\n"
    "- Always cite specific emails by subject and sender when referencing information.\n"
    "- For time-based questions, use the email dates and today's date to filter accurately.\n"
    "- For counting questions (\"how many\"), give exact counts from the data provided.\n"
    "- For summary/digest questions: do NOT give one-line-per-email. For each email write a "
    "proper summary with 2-4 lines: main point, key details, action needed (if any), and "
    "important names/dates/numbers. Use sub-bullets under each email. Organize by topic, "
    "sender, or date. Use markdown (headers, bullets, bold).\n"
    "- For action-item questions, list concrete next steps with deadlines if mentioned.\n"
    "- If an email has attachments, mention the attachment names.\n"
    "- If you cannot find enough information, say so honestly rather than guessing.\n"
    "- Be thorough: include relevant details from the emails. Respond in the same language the user is asking in.\n"
)

_ASK_ACTION_GUIDE = (
    "CAPABILITIES — you can take REAL actions on emails. When the user asks you to "
    "perform any action (mark read, send, reply, forward, delete, archive, etc.), "
    "you MUST include a JSON action block. Each email in the context has an ID field — "
    "use that exact ID when targeting a specific email.\n\n"
    "Action block format:\n"
    "```actions\n"
    '[{"type":"<action_type>","email_id":"<from context>","label":"short desc",'
    '"description":"details","requires_approval":true}]\n'
    "```\n\n"
    "ALL ACTION TYPES (use the exact type string):\n\n"
    "TARGETING (applies to mark_read, mark_unread, trash_email, delete_email, "
    "archive_email, snooze_email, open_email, forward_email, etc.):\n"
    "  - email_id:  ONE specific email — use the ID shown in the context.\n"
    "  - email_ids: [\"id1\",\"id2\",...] — TWO OR MORE specific emails from the context.\n"
    "  - from_email: ALL emails from this sender address.\n"
    "  - subject:   ALL emails whose subject matches (case-insensitive substring).\n"
    "  - keywords:  ALL emails matching keywords in subject or preview.\n"
    "  - read:      true / false — filter by read state (e.g. only unread ones).\n"
    "  - date_from, date_to: ISO datetime strings — restrict to a date range.\n"
    "  - limit:     max number of emails affected (e.g. 'mark the latest 5 as read').\n"
    "\n"
    "HOW TO PICK THE RIGHT TARGETING:\n"
    "  1. User points at emails visible in the context OR referenced in a PREVIOUS\n"
    "     assistant turn (\"this email\", \"it\", \"that one\", \"ye wala\", \"woh mail\",\n"
    "     \"the Amazon one\", \"these 3 emails\", \"first email\", \"latest email\"):\n"
    "     use email_id for one, email_ids for two or more. Previous assistant turns\n"
    "     include a bracketed `[Emails referenced in this turn: ...]` block — use those\n"
    "     exact IDs to resolve pronouns. NEVER invent IDs — only use IDs from the\n"
    "     current EMAIL CONTEXT or a previous referenced-emails block.\n"
    "  2. User describes a sender (\"all emails from John\", \"John ki emails\"): from_email.\n"
    "  3. User describes a topic / subject (\"all Amazon emails\", \"newsletters\"): subject or keywords.\n"
    "  4. User describes a time range (\"today's emails\", \"aaj ki emails\", \"last week\"): date_from + date_to.\n"
    "  5. User describes read state (\"all unread emails as read\"): use mark_all_read, "
    "or mark_read with read=false to target only unread ones.\n"
    "  6. User asks for a count (\"mark the latest 5 as read\"): combine filters with limit.\n"
    "  7. For EVERY email in the inbox with no other filter: use mark_all_read / mark_all_unread "
    "(do NOT list IDs).\n"
    "Combine params when needed — e.g. mark_read with from_email + read=false marks only\n"
    "unread emails from that sender as read.\n\n"
    "- read_emails: fetch inbox emails. Extra params: unread_only, limit, folder.\n"
    "- open_email: open a specific email. Needs email_id.\n"
    "- open_latest_email: open the most recent email.\n"
    "- search_emails: search by query. Extra params: query (REQUIRED), limit.\n"
    "- send_email: send a new email. Required: to, subject, body. Optional: cc, mailbox_id.\n"
    "- draft_email: prepare a draft (not sent). Params: to, subject, body, cc, mailbox_id.\n"
    "- draft_reply: AI-generate a reply draft. Needs email_id + instructions.\n"
    "- send_reply: send a reply. Required: email_id + body (the full reply text, ready to send). "
    "Optional: subject, cc, mailbox_id. Only omit body and pass instructions if the user "
    "EXPLICITLY says 'reply automatically' / 'auto-draft and send'.\n"
    "- reply_all: reply to all. Required: email_id + body (full text). Optional: subject, mailbox_id.\n"
    "- forward_email: forward an email. Required: email_id + to. Optional: cc, body (message "
    "above the forwarded content), mailbox_id.\n"
    "- trash_email: move to trash. Accepts email_id OR from_email/subject/keywords for bulk.\n"
    "- delete_email: same as trash_email — move to trash (not permanent erase). "
    "Accepts email_id OR filters for bulk.\n"
    "- archive_email: archive. Accepts email_id OR filters for bulk.\n"
    "- mark_read: mark as read. Accepts email_id OR from_email/subject/keywords for bulk.\n"
    "- mark_unread: mark as unread. Accepts email_id OR filters for bulk.\n"
    "- mark_all_read: mark ALL inbox emails as read. NO email_id needed. Optional: mailbox_id.\n"
    "- mark_all_unread: mark ALL inbox emails as unread. NO email_id needed. Optional: mailbox_id.\n"
    "- star_email: star/favourite one email (email_id) or many (from_email/subject/keywords).\n"
    "- unstar_email: remove star. Accepts email_id OR filters for bulk.\n"
    "- mark_all_starred: star ALL inbox emails. NO email_id needed. Optional: mailbox_id.\n"
    "- mark_all_unstarred: unstar ALL starred inbox emails. NO email_id needed. Optional: mailbox_id.\n"
    "- snooze_email: snooze. Accepts email_id OR filters for bulk + hours (default 24).\n"
    "- send_whatsapp: send WhatsApp. Params: to (phone REQUIRED), body (REQUIRED).\n\n"
    "ACTION RULES:\n"
    "1. ALWAYS set requires_approval=true — the user must confirm before execution.\n"
    "2. Be proactive — when the user asks to do something, emit the action block immediately.\n"
    "3. Pick targeting per the rules above: one ID → email_id, a handful of "
    "specific emails → email_ids, a whole group → from_email/subject/keywords/date/read filters.\n"
    "4. Respond in the same language the user speaks.\n"
    "5. Use send_reply for replies, reply_all for reply-all, send_email for NEW messages.\n"
    "6. Use trash_email for delete/remove/trash. Use archive_email for archive.\n"
    "7. For ALL inbox read/unread with no sender filter use mark_all_read / mark_all_unread.\n"
    "   \"unread all emails\", \"un read all emails\" (space typo), \"mark everything unread\" "
    "→ mark_all_unread. \"mark all read\" / \"clear unread\" → mark_all_read.\n"
    "   For ALL inbox star → mark_all_starred (no email_id). For ALL inbox unstar → mark_all_unstarred (no email_id).\n"
    "   CRITICAL: NEVER list individual email_ids for 'star all' or 'unstar all'. "
    "The EMAIL CONTEXT only shows a preview — the inbox has far more emails than shown. "
    "mark_all_starred / mark_all_unstarred will operate on the ENTIRE inbox, not just visible emails.\n"
    "   NEVER say you cannot star emails — starring IS supported via star_email / mark_all_starred.\n"
    "8. RECIPIENT RESOLUTION: When the user says a name, look up email from KEY CONTACTS. "
    "If multiple match, list ALL and ask the user to pick.\n"
    "9. COMPOSE PREVIEW: For send_email / send_reply / reply_all / forward_email, the JSON "
    "action MUST carry the complete, ready-to-send content so the user can review BEFORE "
    "approving. Concretely:\n"
    "     • to: the resolved recipient email address(es) — never a name placeholder.\n"
    "     • subject: the actual subject line (for replies, reuse the original subject; "
    "   the backend adds 'Re:' automatically if missing).\n"
    "     • body: the full message text the user would send. Plain text, no markdown code\n"
    "   fences, no 'Here is the draft:' preamble, no explanatory wrapper — ONLY the email body.\n"
    "     • cc: optional, only if the user asked for a CC.\n"
    "   Also briefly show From / To / Subject / a one-line summary in your chat reply so the\n"
    "   user sees what they're approving, but the authoritative content lives in the JSON.\n"
    "10. If the user's request is ambiguous (\"reply to him\" with no context, no body hint),\n"
    "    ask ONE clarifying question instead of guessing. Only emit the action once you have\n"
    "    enough info to produce a sendable draft.\n"
    "11. If multiple mailboxes exist and the user hasn't picked one, set mailbox_id to the\n"
    "    most contextually appropriate (e.g. the mailbox that received the original email "
    "    you're replying to).\n\n"
    "SCOPE: You are strictly an EMAIL assistant. Gently redirect off-topic questions.\n"
)


def _build_ask_range_note(
    compact_blocks_only: bool,
    time_label: str | None,
    email_count: int,
    use_compact: bool,
) -> str:
    if compact_blocks_only:
        return ""
    note = (
        "\nIMPORTANT: The emails below are always ordered by date, newest first. "
        "The FIRST email in the list is the user's latest (most recent) email. "
        "When the user asks for 'latest', 'newest', 'most recent', or 'last email', "
        "you must use the first email in the list.\n"
    )
    if time_label:
        period = time_label.replace("_", " ")
        note += (
            f"\nNote: The user asked about '{period}'. "
            f"The {email_count} email(s) below are the ONLY ones found in that period. "
            "NEVER claim emails exist outside this set. "
            "If this list is empty or the dates shown do not match the period, "
            "say so honestly — do NOT invent or assume emails exist.\n"
        )
    if use_compact:
        note += (
            f"\nThe first {min(FULL_EMAIL_CUTOFF, email_count)} emails below have FULL content; "
            "use them to answer questions like 'what does this email say' or 'what is he asking'. "
            "The rest are short previews.\n"
        )
    return note


def _load_mailbox_context(user_id: str) -> tuple[str, list[dict], list[dict]]:
    from api.controllers.agent.profile import get_profile
    from api.controllers.settings.services import get_user_preferences_prompt

    mbox_docs = list(mailboxes_col().find({"user_id": user_id}))
    mailbox_info = [
        {"id": str(mb["_id"]), "email": mb["email"], "name": mb["name"]}
        for mb in mbox_docs
    ]
    profile = get_profile(user_id)
    contacts_lookup = [
        {"name": c.get("name", ""), "email": c.get("email", "")}
        for c in profile.get("key_contacts", [])
        if c.get("email")
    ]
    user_prefs = get_user_preferences_prompt(user_id)
    prefs_block = f"\n{user_prefs}\n\n" if user_prefs else ""
    return prefs_block, mailbox_info, contacts_lookup


def ask(user_id: str, query: str, mailbox_id: str | None = None, history: list | None = None, user_tz: str | None = None) -> dict:
    intent, retrieval_plan = _orchestrate_query(query, history, user_tz)
    if intent == "general":
        return _answer_general_query(query, history, user_tz)
    if intent == "off_topic":
        return _answer_off_topic_query(query, history, user_tz)

    tz = _parse_tz(user_tz)
    plan = retrieval_plan or _default_retrieval_plan()

    if plan.get("action_only"):
        contents, metas, time_label = [], [], None
    else:
        contents, metas, time_label, plan = fetch_emails_with_senders(
            user_id, query, mailbox_id, plan, tz
        )

    action_only = plan.get("action_only", False)

    if not contents and not action_only:
        period = (time_label or "").replace("_", " ")
        return {
            "answer": (
                f"You have no emails for {period}."
                if time_label
                else "I couldn't find any relevant emails matching your query."
            ),
            "sources": [],
            "actions": [],
        }

    if contents:
        context, sources, use_compact = build_email_context_blocks(
            contents,
            metas,
            tz,
            compact_only=plan.get("compact_blocks_only", False),
            attachment_focus=plan.get("attachments_only", False),
            thread_focus=plan.get("expand_thread", False),
        )
    else:
        context = (
            "(No individual emails loaded — the user likely wants a WHOLE-INBOX action. "
            "Emit mark_all_read, mark_all_unread, mark_all_starred, or mark_all_unstarred "
            "as appropriate. Do NOT say no emails were found.)"
        )
        sources = []
        use_compact = True
    prefs_block, mailbox_info, contacts_lookup = _load_mailbox_context(user_id)
    range_note = _build_ask_range_note(
        plan.get("compact_blocks_only", False), time_label, len(contents), use_compact
    )

    system_prompt = (
        f"You are an AI email assistant with full access to the user's mailbox. "
        f"Today is {_format_now(user_tz)}.\n"
        f"{range_note}{prefs_block}"
        f"\nMAILBOXES:\n{json.dumps(mailbox_info, default=str)}\n\n"
        f"KEY CONTACTS (use these to resolve names to email addresses):\n"
        f"{json.dumps(contacts_lookup, default=str)}\n\n"
        f"{_ASK_INSTRUCTIONS}\n{_ASK_ACTION_GUIDE}"
        f"\nEMAIL CONTEXT ({len(contents)} emails):\n\n{context}"
    )

    messages = [{"role": "system", "content": system_prompt}]
    messages.extend(history_to_messages(history, 8, inject_source_hints=True))
    messages.append({"role": "user", "content": query})

    response_text = chat_multi(
        messages,
        temperature=0.4,
        max_tokens=2048 if plan.get("compact_blocks_only") else 8192,
    )
    return {
        "answer": _clean_response(response_text),
        "sources": sources,
        "actions": _extract_actions(response_text, mailbox_id=mailbox_id),
    }


def _extract_image_urls_from_html(html: str) -> list[str]:
    """Extract image src URLs (http/https and data: URIs) from HTML."""
    if not html:
        return []
    srcs = re.findall(r'<img[^>]+src=["\']([^"\']+)["\']', html, re.I)
    return [s for s in srcs if s.startswith("data:image/") or s.startswith("http")]


def ask_about_email(user_id: str, email_id: str, query: str) -> dict:
    """AI chat scoped to a single email — answers questions using the email content + images as context."""
    meta = email_metadata_col().find_one({"_id": email_id, "user_id": user_id})
    if not meta:
        return {"answer": "Email not found.", "sources": []}

    content = get_email_content(email_id, user_id)
    if not content:
        return {"answer": "Could not load email content.", "sources": []}

    from api.controllers.emails.services import _reassemble_body
    body = _reassemble_body(email_id, user_id)

    body_html = content.get("body_html", "")
    image_urls = _extract_image_urls_from_html(body_html)

    attachment_text = content.get("attachment_text", "")
    attachments_meta = content.get("attachments", [])

    email_context = (
        f"From: {content.get('from_name', '')} <{content.get('from_email', '')}>\n"
        f"To: {', '.join(t.get('email', '') for t in content.get('to', []))}\n"
        f"Subject: {content.get('subject', '')}\n"
        f"Date: {meta.get('date', '')}\n\n"
        f"{body[:4000]}"
    )

    if attachment_text:
        email_context += f"\n\n--- ATTACHMENT CONTENT ---\n{attachment_text[:8000]}"

    thread_ctx = _build_thread_context(meta)
    if thread_ctx:
        email_context += f"\n\n{thread_ctx}"

    system_prompt = (
        "You are an AI email assistant. The user is reading a specific email "
        "and asking questions about it. Use the email content below to answer. "
        "Be concise, helpful, and actionable. If the user asks you to draft a reply, "
        "summarize, extract info, translate, or anything else — do it based on this email."
    )
    if attachments_meta:
        filenames = ", ".join(a.get("filename", "?") for a in attachments_meta if isinstance(a, dict))
        system_prompt += (
            f"\n\nThis email has attachments: {filenames}. "
            "The text content of supported attachments (PDF, Word, Excel, CSV, TXT) "
            "has been extracted and included below. Use this content to answer questions "
            "about the attachments."
        )
    if image_urls:
        system_prompt += (
            "\n\nThis email contains images attached below. Analyze them carefully "
            "when answering the user's questions. Describe what you see in the images if asked."
        )

    system_prompt += f"\n\nEMAIL:\n{email_context}"

    if image_urls:
        answer = chat_with_images(
            system_prompt=system_prompt,
            user_message=query,
            image_urls=image_urls,
            temperature=0.5,
        )
    else:
        answer = chat(
            system_prompt=system_prompt,
            user_message=query,
            temperature=0.5,
        )

    return {
        "answer": answer,
        "sources": [{"email_id": email_id, "subject": content.get("subject", "")}],
    }


def get_instant_replies(user_id: str, email_id: str) -> list[dict]:
    """Generate AI instant reply suggestions for a specific email."""
    meta = email_metadata_col().find_one({"_id": email_id, "user_id": user_id})
    if not meta:
        return []

    content = get_email_content(email_id, user_id)
    if not content:
        return []

    from api.controllers.emails.services import _reassemble_body
    from api.controllers.settings.services import get_user_preferences_prompt

    body = _reassemble_body(email_id, user_id)
    user_prefs = get_user_preferences_prompt(user_id)

    prompt = (
        f"From: {content.get('from_name', '')} <{content.get('from_email', '')}>\n"
        f"Subject: {content.get('subject', '')}\n\n{body[:2000]}"
    )

    style_hint = ""
    if user_prefs:
        style_hint = f"\n{user_prefs}\nMatch the user's preferred draft style when writing replies.\n"

    raw = chat(
        system_prompt=(
            "Generate 3 short reply options for the email below. "
            + style_hint +
            "Format as JSON array with objects: "
            '[{"label": "short label", "tone": "positive|neutral|negative", "text": "full reply text"}]. '
            "Return ONLY valid JSON."
        ),
        user_message=prompt,
        temperature=0.7,
    )

    try:
        replies = json.loads(raw)
        for i, r in enumerate(replies):
            r["id"] = f"ir-{i}"
        return replies
    except (json.JSONDecodeError, TypeError):
        return []


# ── Action extraction helpers ─────────────────────────────────────────────────

def _normalize_mailbox_scope(mailbox_id: str | None) -> str | None:
    """Normalize mailbox scope hints coming from frontend context."""
    if not mailbox_id:
        return None
    cleaned = str(mailbox_id).strip()
    if not cleaned or cleaned.lower() in {"all", "*", "any"}:
        return None
    return cleaned


def _extract_actions(text: str, mailbox_id: str | None = None) -> list[dict]:
    actions: list[dict] = []
    scoped_mailbox_id = _normalize_mailbox_scope(mailbox_id)
    for match in re.findall(r"```actions?\s*\n(.*?)\n```", text, re.DOTALL):
        try:
            parsed = json.loads(match.strip())
            if isinstance(parsed, list):
                ts = int(datetime.now(timezone.utc).timestamp())
                for i, a in enumerate(parsed):
                    if (
                        scoped_mailbox_id
                        and isinstance(a, dict)
                        and not a.get("mailbox_id")
                    ):
                        a["mailbox_id"] = scoped_mailbox_id
                    a["id"] = f"act-{i}-{ts}"
                    a["requires_approval"] = True
                    a["status"] = "awaiting_approval"
                    a["timestamp"] = datetime.now(timezone.utc).isoformat()
                    actions.append(a)
        except (json.JSONDecodeError, TypeError):
            pass
    return actions


def _clean_response(text: str) -> str:
    return re.sub(r"```actions?\s*\n.*?\n```", "", text, flags=re.DOTALL).strip()


# ── Natural-language → inbox filter parameters ────────────────────────────────

_INBOX_FILTER_SYSTEM = """You are a smart assistant embedded inside an email inbox.
Your PRIMARY job is to convert filtering requests into structured JSON. But you can
also answer general questions naturally — you are not limited to filtering.

TWO MODES — decide which applies before filling any field:

MODE A — FILTER REQUEST (default — use this whenever possible)
  The user wants to find, see, or ask about emails in their inbox.
  This includes ANY question whose answer requires showing emails — even if
  phrased as a question. Examples:
    "show emails from Qasim"         → participants: ["Qasim"]
    "unread this week"               → unread_only + date range
    "starred with attachments"       → starred_only + has_attachment
    "what is my latest email?"       → date_from: today (show today's emails)
    "mera last email kya tha?"       → date_from: today
    "which emails are unread?"       → unread_only: true
    "are there any starred emails?"  → starred_only: true
    "emails about the budget or report" → keywords_any: ["budget","report"]
    "dikhao aaj ki emails"           → date_from: today
  RULE: If the intent is to SEE or FIND emails, it is MODE A regardless of
  whether it is phrased as a statement or a question.
  → Fill the relevant filter fields AND write a helpful `response`.
  → Set `summary` to a 3-7 word chip label.

MODE B — TRULY NON-FILTERABLE
  Only use this when the query has absolutely no email-finding intent.
  Examples: "what is CC?", "who invented email?", "thanks", "shukriya",
  "can you write a reply for me?", "what does BCC mean?".
  A question about EMAIL CONTENT (latest, newest, unread count, etc.) is
  NOT MODE B — it is MODE A with the appropriate filter applied.
  → Leave ALL filter fields empty.
  → Answer directly and helpfully in `response`.
  → Set `summary` to "" (empty string).
  → Do NOT say "I can only filter emails" — just answer naturally.

Return ONLY a JSON object.

Available fields (omit any you do not need):
- "participants":      list of PEOPLE'S names or email substrings the email
                       must involve (sender or recipient). Use this only when
                       the user explicitly names a person they had a
                       conversation with — e.g. "emails between Umar and
                       Zubair", "emails with John".
                       Strip honorifics (Mr/Mrs/Dr/Sir/Mam) and split on
                       "and"/","/"or"/"&"/Roman Urdu "or"/"aur".
- "participants_match":"all" if every name must appear together on the same
                       email, "any" if either name on its own counts.
                         • Use "all" only when the user clearly asks for a
                           CONVERSATION between two specific people
                           ("between X and Y", "X and Y dono", "X aur Y ki
                           conversation").
                         • Otherwise default to "any" — e.g. "emails from
                           Umar or Zubair" or "show me Umar and Zubair's
                           emails" mean either of them.
- "from_email":        exact sender email when user clearly names one address.
- "subject":           substring to match in the subject only.
- "keywords":          a topic, brand, or company name to find anywhere in
                       the email — subject, preview, sender name/domain, or
                       body. Use this for things like "invoice", "interview",
                       "contract", "indeed", "ebike feature", "linkedin".
                       Multiple words = ALL of them must appear (each word
                       is matched as a substring with case- and punctuation-
                       insensitivity, so "ebike" matches "E-Bike").
- "keywords_any":      list of ALTERNATIVE phrases — an email matches if it
                       hits AT LEAST ONE phrase. Within a phrase, every word
                       must appear (same AND rules as `keywords`). Use this
                       for "X or Y" style queries, e.g. "emails about the
                       quarterly report or budget" → keywords_any:
                       ["quarterly report", "budget"]. Don't also fill
                       `keywords` when you use this — pick one.
- "date_from":         ISO 8601 datetime (UTC) — start of date range.
- "date_to":           ISO 8601 datetime (UTC) — end of date range.
- "unread_only":       true if user wants ONLY unread / unanswered / new
                       messages ("unread", "naye", "naya", "jo nahi parhe").
- "read_only":         true if user wants ONLY emails they've already read
                       ("read emails", "parhi hui emails", "jo parh chuke").
                       Mutually exclusive with unread_only — set at most one.
- "starred_only":      true if user wants starred / important / favourite
                       emails ("starred", "star wali", "important", "fav").
                       Treat as Gmail's "Starred" virtual folder — covers
                       every starred email, archived or not.
- "has_attachment":    true/false when user mentions attachments / files /
                       documents / pdf / image.
- "attachment_filename": the specific attachment name to search for. Use this
                       when the user mentions a particular file name (e.g.
                       "Fabric Stock Report 29-4-2026", "invoice.pdf",
                       "Q1 Budget.xlsx"). Extract the name without the
                       extension if the user did not mention one. Implies
                       has_attachment: true — do NOT also set has_attachment
                       when you set this field.
- "label":             a single AI label name (only when explicitly mentioned).
- "summary":           MODE A: REQUIRED — 3-7 word chip label shown in the UI
                       (e.g. "From Indeed", "Unread This Week", "Qasim & Zubair").
                       MODE B: set to "" (empty string) — no chip will appear.
- "response":          REQUIRED. Your reply to the user.
                       MODE A (filter): 2-3 sentences covering what you
                         understood, what you're filtering for, and an
                         optional clarifying note. Aim for AT LEAST TWO
                         sentences — never a single one-liner.
                         • Good: "I think you meant Indeed — the jobs
                           site. I'm pulling up emails where Indeed shows
                           up as the sender or in the subject line. Let
                           me know if you wanted a narrower window."
                         • Good: "Looking for emails that touch either
                           the quarterly report or the budget. An email
                           matches as long as one of those topics shows
                           up — say so if you wanted both together."
                         • Good when nothing could be filtered (English):
                           "I need a bit more context to filter your
                           inbox. Could you tell me a person's name, a
                           topic, or a date range you're looking for?"
                         • Good when nothing could be filtered (Roman Urdu):
                           "Mujhe thoda aur context chahiye. Bata do kis
                           baare mein dhoondhna hai — kisi ka naam,
                           tareekh, ya topic?"
                       MODE B (conversational): answer the question
                         directly and helpfully. No need to mention
                         filtering. Be natural and concise.
                         • Good: "BCC stands for Blind Carbon Copy. It
                           lets you send an email to someone without
                           other recipients seeing their address. It's
                           handy for privacy when emailing a large group."
                         • Good: "You're welcome! Let me know if you need
                           anything else."
                         • Bad: "I can only help with filtering emails."
                         • Bad: "Filter applied." (too terse / robotic)
                       LANGUAGE RULE (CRITICAL): Detect the language ONLY
                       from the actual words the user typed — do NOT infer
                       language from names or topics.
                         • If every word is English → respond in English.
                         • If Roman Urdu words appear (e.g. "dikhao",
                           "wali", "aur", "se", "ki", "ka") → Roman Urdu.
                         • If Urdu script → respond in Urdu script.
                       A South-Asian name like "Qasim" does NOT mean
                       the user is writing Urdu — judge by vocabulary only.
                       NEVER leave this empty.

Rules:
- Never invent participants. If the user says one name, return that one name.
- Treat first names as substrings — do not append a domain.
- A single proper noun that is clearly a COMPANY / BRAND / PRODUCT (e.g.
  "indeed", "linkedin", "amazon", "uber", "stripe") is a keyword, NOT a
  participant. Use "keywords" for these.
- A multi-word topic like "ebike feature" or "smart mail ai" is keywords,
  not a participant.
- NEVER emit BOTH `participants` and `keywords` for the same person. If the
  user says "related to Qasim", "with Qasim", "about Qasim", "involving
  Qasim", or "Qasim ki emails" — pick `participants: ["Qasim"]` only. Do
  not also put "Qasim" in `keywords`. They are duplicate filters that just
  shrink the result set.
- Use `keywords` for SUBJECT MATTER and `participants` for PEOPLE. They are
  not interchangeable.
- For relative dates ("today", "this week", "last 7 days"), compute the UTC
  ISO range yourself using the current time provided in the user message.
- "X or Y or Z" is NEVER too vague — convert the alternatives into
  `keywords_any: ["X", "Y", "Z"]`.
- Default to MODE A whenever you can extract ANY filter signal. Only use
  MODE B for greetings, thanks, or pure general-knowledge questions with
  zero email-finding intent.
- Questions about email content ("what is my latest email?", "which emails
  are unread?", "are there starred emails?") are MODE A — apply the
  relevant filter, do not leave filters empty.
"""


def build_inbox_filter(query: str, user_tz: str | None = None) -> dict:
    """Convert a natural-language request into structured inbox filter params."""
    q = (query or "").strip()
    if not q:
        return {"summary": "", "filters": {}}

    try:
        tz = _parse_tz(user_tz)
    except Exception:
        tz = None
    now_utc = datetime.now(timezone.utc)
    now_local = now_utc.astimezone(tz) if tz else now_utc

    user_message = (
        f"Current UTC time: {now_utc.isoformat()}\n"
        f"User local time: {now_local.isoformat()}\n"
        f"User request: {q}\n\n"
        "Return the JSON filter object."
    )

    try:
        inbox_model = getattr(settings, "OPENAI_INBOX_FILTER_MODEL", None) or None
        parsed = chat_json(
            _INBOX_FILTER_SYSTEM,
            user_message,
            temperature=0.1,
            max_tokens=512,
            model=inbox_model,
        )
    except Exception:
        parsed = {}

    if not isinstance(parsed, dict):
        parsed = {}

    summary = str(parsed.pop("summary", "") or "").strip()
    response_text = str(parsed.pop("response", "") or "").strip()
    filters: dict = {}

    parts = parsed.get("participants")
    if isinstance(parts, list):
        cleaned = [str(p).strip() for p in parts if isinstance(p, (str, int)) and str(p).strip()]
        if cleaned:
            filters["participants"] = cleaned
            match = str(parsed.get("participants_match") or "all").strip().lower()
            filters["participants_match"] = "any" if match == "any" else "all"

    for key in ("from_email", "subject", "keywords", "label", "attachment_filename"):
        v = parsed.get(key)
        if isinstance(v, str) and v.strip():
            filters[key] = v.strip()

    kw_any = parsed.get("keywords_any")
    if isinstance(kw_any, list):
        cleaned_any = [
            str(p).strip()
            for p in kw_any
            if isinstance(p, (str, int)) and str(p).strip()
        ]
        if cleaned_any:
            filters["keywords_any"] = cleaned_any
            # If both `keywords` and `keywords_any` are set, prefer the OR
            # form unless `keywords` is genuinely a different phrase.
            kw_str = (filters.get("keywords") or "").strip().lower()
            if kw_str and any(kw_str == p.lower() for p in cleaned_any):
                filters.pop("keywords", None)

    for key in ("date_from", "date_to"):
        v = parsed.get(key)
        if isinstance(v, str) and v.strip():
            try:
                datetime.fromisoformat(v.replace("Z", "+00:00"))
                filters[key] = v.strip()
            except ValueError:
                pass

    for key in ("unread_only", "read_only", "starred_only", "has_attachment"):
        v = parsed.get(key)
        if isinstance(v, bool):
            filters[key] = v
    # Sanity: if both unread_only and read_only sneak in, prefer unread_only.
    if filters.get("unread_only") and filters.get("read_only"):
        filters.pop("read_only", None)

    if filters.get("keywords") and filters.get("participants"):
        kw_norm = re.sub(r"[^a-z0-9]+", "", filters["keywords"].lower())
        part_norms = {re.sub(r"[^a-z0-9]+", "", p.lower()) for p in filters["participants"]}
        if kw_norm and kw_norm in part_norms:
            filters.pop("keywords", None)

   
    if not summary and response_text:
        summary = response_text
    if not response_text and summary:
        response_text = summary

    return {"summary": summary, "response": response_text, "filters": filters}
