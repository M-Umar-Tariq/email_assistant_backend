
"""AI features for individual emails and email conversations."""

import re
from datetime import datetime, timedelta, timezone

from api.controllers.assistant import dal
from api.controllers.settings.services import (
    get_settings,
    get_user_preferences_prompt,
)

from api.controllers.assistant.ai_context import email_as_text
from api.prompts import (
    ASK_ABOUT_EMAIL_PROMPT,
    ATTACHMENT_NOTE,
    EMAIL_BLOCK,
    IMAGES_ATTACHED_NOTE,
    INSTANT_REPLIES_JSON,
    INSTANT_REPLIES_PROMPT,
    PREFERENCES_NOTE,
    STYLE_NOTE,
    THREAD_SUMMARY_PROMPT,
)
from api.controllers.assistant.llm import (
    chat,
    chat_with_images,
    parse_json_value,
)


# --------------------------------------------------
# Constants
# --------------------------------------------------

THREAD_SUMMARY_MIN_REPLIES = 2
MIN_BODY_CHARS_FOR_SUMMARY = 25
BODY_CHARS_FOR_REPLIES = 2000
SUMMARY_MAX_TOKENS = 600

_IMAGE_SKIP_HINTS = (
    "pixel",
    "track",
    "beacon",
    "spacer",
    "1x1",
    "clear.gif",
    "google-analytics",
    "doubleclick",
    "email-open",
    "open.php",
)


def _vision_image_urls(html: str, *, limit: int = 3) -> list[str]:
    """Remote images OpenAI can fetch — skip trackers and decorative icons."""
    sources = re.findall(
        r"""<img[^>]+src=["']([^"']+)["']""",
        html or "",
        re.IGNORECASE,
    )
    picked: list[str] = []
    for src in sources:
        if not src.startswith("https://"):
            continue
        lower = src.lower()
        if any(hint in lower for hint in _IMAGE_SKIP_HINTS):
            continue
        picked.append(src)
        if len(picked) >= limit:
            break
    return picked


# --------------------------------------------------
# Ask AI About a Specific Email
# --------------------------------------------------

def ask_about_email(
    user_id: str,
    email_id: str,
    question: str,
) -> dict | None:

    # Find the selected email
    doc = dal.get_email_doc(user_id, email_id)

    if not doc:
        return None

    attachment_names = []

    for attachment in doc.get("attachments") or []:
        if isinstance(attachment, dict):
            fname = attachment.get("filename", "").strip()
            if fname:
                attachment_names.append(fname)

    # Get email HTML content
    html_map = dal.get_email_html_map(email_id)

    html = (
        html_map.get(doc.get("message_id"))
        or ""
    )

    images = _vision_image_urls(html)

    system_prompt = ASK_ABOUT_EMAIL_PROMPT
    if attachment_names:
        system_prompt += ATTACHMENT_NOTE.format(names=", ".join(attachment_names))
    system_prompt += EMAIL_BLOCK.format(email_text=email_as_text(doc))
    vision_prompt = system_prompt + (IMAGES_ATTACHED_NOTE if images else "")

    def _answer_text_only() -> str:
        return chat(
            system_prompt,
            question,
            temperature=0.5,
            tier="flagship",
        )

    # Generate AI answer — fall back to text if remote images cannot be fetched (403, etc.)
    if images:
        try:
            answer = chat_with_images(
                vision_prompt,
                question,
                images,
                tier="flagship",
            )
        except Exception:
            answer = _answer_text_only()
    else:
        answer = _answer_text_only()

    # Return answer and email reference
    return {
        "answer": answer.strip(),
        "sources": [
            {
                "email_id": email_id,
                "subject": doc.get("subject", ""),
            }
        ],
    }


# --------------------------------------------------
# Generate Instant Email Replies
# --------------------------------------------------

def instant_replies(
    user_id: str,
    email_id: str,
) -> list[dict] | None:

    # Find selected email
    doc = dal.get_email_doc(user_id, email_id)

    if not doc:
        return None

    # Get user's writing preferences
    preferences = get_user_preferences_prompt(user_id)

    system_prompt = INSTANT_REPLIES_PROMPT
    if preferences:
        system_prompt += STYLE_NOTE.format(preferences=preferences)
    system_prompt += INSTANT_REPLIES_JSON

    # Convert email into text for the AI
    email_text = email_as_text(
        doc,
        body_chars=BODY_CHARS_FOR_REPLIES,
    )

    # Generate suggested replies with Fast model
    raw = chat(
        system_prompt=system_prompt,
        user_message=email_text,
        temperature=0.7,
        tier="fast",
    )

    # Parse AI response
    replies = parse_json_value(raw)

    # Handle object wrapper e.g. {"replies": [...]}
    if isinstance(replies, dict):
        for key in ("replies", "options", "suggestions", "items", "data"):
            if isinstance(replies.get(key), list):
                replies = replies[key]
                break

    if not isinstance(replies, list):
        return []

    # Format valid replies
    results = []

    for index, reply in enumerate(replies):

        if not isinstance(reply, dict):
            continue

        text = reply.get("text") or reply.get("reply") or reply.get("body") or reply.get("message")
        if not text:
            continue

        results.append({
            "id": f"ir-{index}",
            "label": reply.get("label") or f"Option {index + 1}",
            "tone": reply.get("tone") or "neutral",
            "text": str(text).strip(),
        })

    return results


# --------------------------------------------------
# Count Email Thread Replies
# --------------------------------------------------

def _reply_count(doc: dict) -> int:

    # Count received replies
    thread_replies = doc.get("thread_replies") or []

    # Count sent replies
    sent_replies = doc.get("sent_replies") or []

    return len(thread_replies) + len(sent_replies)


# --------------------------------------------------
# Generate Email Thread Summary
# --------------------------------------------------

def thread_summary(
    user_id: str,
    email_id: str,
    force: bool = False,
) -> dict | None:
    """Generate or retrieve a cached summary of an email conversation."""

    # Step 1: Check whether thread summaries are enabled
    settings = get_settings(user_id) or {}

    enabled = bool(
        settings.get("thread_summaries", True)
    )

    # Step 2: Find the selected email
    doc = dal.get_email_doc(user_id, email_id)

    if not doc:
        return None

    # Step 3: Count total messages in the thread
    replies = _reply_count(doc)

    # Include the original email
    thread_count = replies + 1

    # Step 4: Check whether summaries are disabled
    if not enabled and not force:
        return {
            "summary": None,
            "enabled": False,
            "thread_count": thread_count,
        }

    # Step 5: Skip only when there is almost nothing to read — single emails can summarise.
    readable = (
        doc.get("body_text")
        or doc.get("preview")
        or doc.get("attachment_text")
        or ""
    ).strip()[:800]
    if replies < THREAD_SUMMARY_MIN_REPLIES and len(readable) < MIN_BODY_CHARS_FOR_SUMMARY:
        return {
            "summary": None,
            "enabled": enabled,
            "thread_count": thread_count,
            "reason": "too_short",
        }

    # Step 6: Check for an existing cached summary
    generated_at = doc.get("thread_summary_at")

    cached_summary = doc.get("ai_summary")

    cached_reply_count = doc.get(
        "thread_summary_reply_count"
    )

    if (
        not force
        and cached_summary
        and cached_reply_count == replies
    ):

        # Format cached generation date
        if isinstance(generated_at, datetime):
            generated_at = generated_at.isoformat()

        return {
            "summary": cached_summary,
            "enabled": enabled,
            "thread_count": thread_count,
            "cached": True,
            "generated_at": generated_at,
        }

    # Step 7: Get user's writing preferences
    preferences = get_user_preferences_prompt(user_id)

    # Get email subject
    subject = (
        doc.get("subject") or ""
    )[:120]

    system_prompt = THREAD_SUMMARY_PROMPT.format(subject=subject, thread_count=thread_count)
    if preferences:
        system_prompt += PREFERENCES_NOTE.format(preferences=preferences)

    # Step 9: Convert thread into AI-readable text
    email_text = email_as_text(doc)

    # Step 10: Generate thread summary with Flagship model
    summary = chat(
        system_prompt=system_prompt,
        user_message=email_text,
        temperature=0.4,
        max_tokens=SUMMARY_MAX_TOKENS,
        tier="flagship",
    ).strip()

    # Step 11: Save generated summary
    now = datetime.now(timezone.utc)

    dal.save_thread_summary(
        email_id,
        summary,
        replies,
        now,
    )

    # Step 12: Return generated summary
    return {
        "summary": summary,
        "enabled": enabled,
        "thread_count": thread_count,
        "cached": False,
        "generated_at": now.isoformat(),
    }


# --------------------------------------------------
# Follow-Up and "Needs Reply" Tracker
# --------------------------------------------------

_FOLLOW_UP_ACTION_RE = re.compile(
    r"(?:\?|let me know|can you|could you|please reply|waiting for|"
    r"any update|status on|your thoughts|what do you think|feedback|"
    r"review and|confirm if|are you able|action required|follow[- ]up|kindly respond)",
    re.IGNORECASE,
)

_AUTOMATED_SENDER_RE = re.compile(
    r"(?:noreply|no-reply|donotreply|notifications?|alerts?|mailer-daemon|"
    r"bounce|newsletters?|marketing|promo(?:tions?)?|billing|invoicing|automated|digest)@",
    re.IGNORECASE,
)


def get_follow_ups(
    user_id: str,
    days: int = 3,
    limit: int = 20,
) -> list[dict]:
    """Find received emails waiting for user reply or follow-up."""
    now = datetime.now(timezone.utc)
    older_than = now - timedelta(days=max(1, days))

    candidates = dal.find_unanswered_inbox_emails(
        user_id,
        older_than=older_than,
        limit=max(10, limit * 3),
    )

    follow_ups = []

    for doc in candidates:
        from_email = (doc.get("from_email") or "").strip().lower()
        if _AUTOMATED_SENDER_RE.search(from_email):
            continue

        subject = doc.get("subject") or ""
        preview = doc.get("preview") or ""
        body_sample = (doc.get("body_text") or "")[:1500]
        combined = f"{subject}\n{preview}\n{body_sample}"

        has_question = "?" in combined
        has_action = bool(_FOLLOW_UP_ACTION_RE.search(combined))
        is_priority = doc.get("priority") == "high" or doc.get("is_starred")

        if not (has_question or has_action or is_priority):
            continue

        email_date = doc.get("date")
        days_waiting = 0
        if isinstance(email_date, str):
            try:
                email_date = datetime.fromisoformat(email_date.replace("Z", "+00:00"))
            except Exception:
                pass

        if isinstance(email_date, datetime):
            if email_date.tzinfo is None:
                email_date = email_date.replace(tzinfo=timezone.utc)
            days_waiting = max(0, (now - email_date).days)

        snippet = preview or body_sample[:160]
        # Look for explicit question sentence
        for part in re.split(r"[.!\n]", combined):
            clean_part = part.strip()
            if "?" in clean_part and len(clean_part) > 10:
                snippet = clean_part
                break

        follow_ups.append({
            "email_id": str(doc["_id"]),
            "subject": subject,
            "from_name": doc.get("from_name") or "",
            "from_email": doc.get("from_email") or "",
            "date": email_date.isoformat() if isinstance(email_date, datetime) else str(email_date or ""),
            "days_waiting": days_waiting,
            "snippet": snippet[:200],
            "priority": doc.get("priority") or "medium",
            "is_starred": bool(doc.get("is_starred")),
        })

        if len(follow_ups) >= limit:
            break

    return follow_ups
