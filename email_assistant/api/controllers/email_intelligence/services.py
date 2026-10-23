"""AI features scoped to a single email, plus natural-language inbox filters."""

import re
from datetime import datetime, timezone

from django.conf import settings

from api.controllers.settings.services import get_settings, get_user_preferences_prompt
from api.emails import bodies
from api.emails.store import find_email
from api.utils.ai_context import email_as_text, parse_timezone
from api.utils.llm import chat, chat_json, chat_with_images, parse_json_value
from database.db import email_metadata_col

THREAD_SUMMARY_MIN_REPLIES = 2


def ask_about_email(user_id: str, email_id: str, question: str) -> dict | None:
    doc = find_email(user_id, email_id)
    if not doc:
        return None
    system_prompt = (
        "You are an email assistant. The user is reading the email below and asks about it. "
        "Be concise and actionable; summarise, extract details, translate or draft replies as asked. "
        "Answer in the user's language."
    )
    names = [a.get("filename", "") for a in doc.get("attachments") or [] if isinstance(a, dict)]
    if names:
        system_prompt += f"\nAttachments: {', '.join(names)} (readable text is included below)."
    system_prompt += f"\n\nEMAIL:\n{email_as_text(doc)}"

    html = bodies.html_by_message(email_id).get(doc.get("message_id")) or ""
    images = [src for src in re.findall(r'<img[^>]+src=["\']([^"\']+)["\']', html, re.IGNORECASE)
              if src.startswith(("https://", "data:image/"))]
    if images:
        answer = chat_with_images(system_prompt + "\nThe email's images are attached.", question, images)
    else:
        answer = chat(system_prompt, question, temperature=0.5)
    return {"answer": answer.strip(), "sources": [{"email_id": email_id, "subject": doc.get("subject", "")}]}


def instant_replies(user_id: str, email_id: str) -> list[dict] | None:
    doc = find_email(user_id, email_id)
    if not doc:
        return None
    preferences = get_user_preferences_prompt(user_id)
    raw = chat(
        system_prompt=(
            "Write 3 short alternative replies to the email below. "
            + (f"\n{preferences}\nMatch the user's preferred style.\n" if preferences else "")
            + 'Return ONLY a JSON array: [{"label": "short label", "tone": "positive|neutral|negative", "text": "full reply"}].'
        ),
        user_message=email_as_text(doc, body_chars=2000),
        temperature=0.7,
    )
    replies = parse_json_value(raw)
    if not isinstance(replies, list):
        return []
    return [{**reply, "id": f"ir-{i}"} for i, reply in enumerate(replies) if isinstance(reply, dict) and reply.get("text")]


def _reply_count(doc: dict) -> int:
    return len(doc.get("thread_replies") or []) + len(doc.get("sent_replies") or [])


def thread_summary(user_id: str, email_id: str, force: bool = False) -> dict | None:
    """Catch-up summary for long conversations; cached until the thread changes."""
    enabled = bool(get_settings(user_id)["thread_summaries"])
    doc = find_email(user_id, email_id)
    if not doc:
        return None
    replies = _reply_count(doc)
    thread_count = replies + 1
    if not enabled and not force:
        return {"summary": None, "enabled": False, "thread_count": thread_count}
    if replies < THREAD_SUMMARY_MIN_REPLIES:
        return {"summary": None, "enabled": enabled, "thread_count": thread_count, "reason": "too_short"}

    generated_at = doc.get("thread_summary_at")
    if not force and doc.get("ai_summary") and doc.get("thread_summary_reply_count") == replies:
        return {
            "summary": doc["ai_summary"], "enabled": enabled, "thread_count": thread_count, "cached": True,
            "generated_at": generated_at.isoformat() if isinstance(generated_at, datetime) else generated_at,
        }

    preferences = get_user_preferences_prompt(user_id)
    summary = chat(
        system_prompt=(
            "Summarise this email conversation so the reader can catch up (not a reply draft).\n"
            f"Line 1: Thread: {(doc.get('subject') or '')[:120]} ({thread_count} messages)\n"
            "Then 3-6 lines starting with • covering: what it is about, key updates in order, "
            "who said what last, open questions or action items. Use names, under 200 words."
            + (f"\n{preferences}" if preferences else "")
        ),
        user_message=email_as_text(doc),
        temperature=0.4,
        max_tokens=600,
    ).strip()
    now = datetime.now(timezone.utc)
    email_metadata_col().update_one(
        {"_id": email_id},
        {"$set": {"ai_summary": summary, "thread_summary_at": now, "thread_summary_reply_count": replies}},
    )
    return {"summary": summary, "enabled": enabled, "thread_count": thread_count, "cached": False,
            "generated_at": now.isoformat()}


# ── Natural language → inbox filters ─────────────────────────────────────────

_INBOX_FILTER_PROMPT = """You turn a request typed in an email inbox's search box into filters.

If the user wants to see/find emails (even phrased as a question like "what is my latest email?"),
fill the relevant filter fields. Only if the message has no email-finding intent at all
(e.g. "what does BCC mean?", "thanks") leave every filter empty and just answer.

Fields (omit those you don't need):
- participants: list of people's names or email fragments (sender or recipient). Strip titles
  (Mr/Dr/Sir). Split "X and Y" / "X aur Y" into separate names. Never invent people.
- participants_match: "all" only for a conversation between specific people ("between X and Y"),
  otherwise "any".
- from_email: an exact sender address the user typed.
- subject: text that must appear in the subject.
- keywords: a topic/company/product to find anywhere (all words must appear). Companies and brands
  (indeed, linkedin, amazon) are keywords, not participants. Never repeat a participant as a keyword.
- keywords_any: alternatives for "X or Y" requests (an email matches if any phrase matches).
- date_from / date_to: ISO-8601 UTC datetimes computed from the current time given below.
- unread_only / read_only / starred_only / has_attachment: booleans.
- attachment_filename: a specific attachment name (implies has_attachment).
- label: one of the user's label names, only when explicitly mentioned.
- summary: 3-7 word chip label for the filter (e.g. "From Indeed", "Unread This Week"), or "" when
  no filter applies.
- response: REQUIRED. 2-3 friendly sentences explaining what you are showing (or a direct answer
  when no filter applies). Reply in the language of the user's words: English → English,
  Roman Urdu → Roman Urdu, Urdu script → Urdu script. Names do not determine language.

Return ONLY a JSON object."""

_STRING_FILTERS = ("from_email", "subject", "keywords", "label", "attachment_filename")
_BOOL_FILTERS = ("unread_only", "read_only", "starred_only", "has_attachment")


def _clean_list(value) -> list[str]:
    return [str(item).strip() for item in value if str(item).strip()] if isinstance(value, list) else []


def _valid_datetime(value) -> bool:
    try:
        datetime.fromisoformat(str(value).replace("Z", "+00:00"))
        return True
    except ValueError:
        return False


def build_inbox_filter(query: str, timezone_name: str | None = None) -> dict:
    tz = parse_timezone(timezone_name)
    now = datetime.now(timezone.utc)
    try:
        parsed = chat_json(
            _INBOX_FILTER_PROMPT,
            f"Current UTC time: {now.isoformat()}\nUser local time: {(now.astimezone(tz) if tz else now).isoformat()}\n"
            f"User request: {query}",
            temperature=0.1,
            max_tokens=512,
            model=settings.OPENAI_INBOX_FILTER_MODEL,
        )
    except Exception:
        parsed = {}

    filters: dict = {}
    participants = _clean_list(parsed.get("participants"))
    if participants:
        filters["participants"] = participants
        filters["participants_match"] = "all" if parsed.get("participants_match") == "all" else "any"
    for key in _STRING_FILTERS:
        if isinstance(parsed.get(key), str) and parsed[key].strip():
            filters[key] = parsed[key].strip()
    keywords_any = _clean_list(parsed.get("keywords_any"))
    if keywords_any:
        filters["keywords_any"] = keywords_any
        if filters.get("keywords", "").lower() in {k.lower() for k in keywords_any}:
            filters.pop("keywords")
    for key in ("date_from", "date_to"):
        if isinstance(parsed.get(key), str) and _valid_datetime(parsed[key]):
            filters[key] = parsed[key].strip()
    for key in _BOOL_FILTERS:
        if isinstance(parsed.get(key), bool):
            filters[key] = parsed[key]
    if filters.get("unread_only") and filters.get("read_only"):
        filters.pop("read_only")
    if filters.get("keywords") and participants:
        normalized = {re.sub(r"[^a-z0-9]", "", p.lower()) for p in participants}
        if re.sub(r"[^a-z0-9]", "", filters["keywords"].lower()) in normalized:
            filters.pop("keywords")

    summary = str(parsed.get("summary") or "").strip()
    response = str(parsed.get("response") or "").strip() or summary
    if not response:
        response = "I couldn't work out a filter from that. Try a name, a topic or a date range."
    return {"summary": summary if filters else "", "response": response, "filters": filters}
