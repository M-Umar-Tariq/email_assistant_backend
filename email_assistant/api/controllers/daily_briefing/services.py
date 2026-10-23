from datetime import datetime, timezone

from api.controllers.calendar.services import today_meeting_stats
from api.emails.queries import folder_clauses, received_since, start_of_utc_day
from api.controllers.settings.services import get_user_preferences_prompt
from api.utils.llm import chat_json
from database.db import email_metadata_col, mailboxes_col

NO_EMAIL_SUMMARY = "No emails received today."


def _mailboxes(user_id: str, mailbox_id: str | None) -> list[dict]:
    query = {"user_id": user_id}
    docs = list(mailboxes_col().find(query).sort("created_at", 1))
    return [mb for mb in docs if not mailbox_id or str(mb["_id"]) == mailbox_id]


def get_briefing(user_id: str, mailbox_id: str | None = None) -> dict:
    col = email_metadata_col()
    now = datetime.now(timezone.utc)
    unread = [*folder_clauses(user_id, "inbox", mailbox_id, now), {"read": False}]
    today = [*folder_clauses(user_id, "inbox", mailbox_id, now), received_since(start_of_utc_day(now))]
    meetings = today_meeting_stats(user_id, mailbox_id)

    mailbox_rows = [
        {
            "id": str(mb["_id"]),
            "name": mb.get("name", ""),
            "email": mb.get("email", ""),
            "color": mb.get("color", "#0ea5e9"),
            "unread": col.count_documents({"$and": [*folder_clauses(user_id, "inbox", str(mb["_id"]), now), {"read": False}]}),
            "synced": mb.get("sync_status") == "synced",
            "last_sync": mb.get("last_sync_at"),
            "sync_status": mb.get("sync_status", "pending"),
        }
        for mb in _mailboxes(user_id, mailbox_id)
    ]
    return {
        "stats": {
            "unread_total": col.count_documents({"$and": unread}),
            "high_priority": col.count_documents({"$and": [*today, {"priority": "high"}]}),
            **meetings,
        },
        "mailboxes": mailbox_rows,
    }


def generate_ai_briefing(user_id: str, mailbox_id: str | None = None) -> list[dict]:
    """One short AI summary of today's emails per mailbox."""
    mailboxes = _mailboxes(user_id, mailbox_id)
    now = datetime.now(timezone.utc)
    sections, todays = [], {}
    for index, mb in enumerate(mailboxes):
        clauses = [*folder_clauses(user_id, "inbox", str(mb["_id"]), now), received_since(start_of_utc_day(now))]
        emails = list(email_metadata_col().find(
            {"$and": clauses}, {"subject": 1, "from_name": 1, "from_email": 1, "priority": 1, "read": 1},
        ).sort("date", -1).limit(15))
        todays[index] = emails
        if emails:
            lines = "\n".join(
                f"  - From: {e.get('from_name') or e.get('from_email')} | Subject: {e.get('subject', '')} | "
                f"Priority: {e.get('priority', 'medium')} | {'Read' if e.get('read') else 'Unread'}"
                for e in emails
            )
            sections.append(f"[{index}] Mailbox: {mb['name']} ({mb['email']}) — {len(emails)} emails today:\n{lines}")

    summaries: dict[int, str] = {}
    if sections:
        prefs = get_user_preferences_prompt(user_id)
        result = chat_json(
            "You summarise today's emails for each mailbox separately. "
            + (f"\n{prefs}\nPrioritise what the user marked as important.\n" if prefs else "")
            + 'Return JSON: {"summaries": [{"index": <number in brackets>, "summary": "2-3 bullet points using •"}]}. '
            "Mention specific senders and subjects. Be concise and actionable.",
            "\n\n".join(sections),
            temperature=0.4,
        )
        for item in result.get("summaries") or []:
            if isinstance(item, dict) and isinstance(item.get("index"), int) and item.get("summary"):
                summaries[item["index"]] = str(item["summary"])

    return [
        {
            "mailbox_name": mb["name"],
            "mailbox_email": mb["email"],
            "color": mb.get("color", "#0ea5e9"),
            "today_count": len(todays[index]),
            "summary": summaries.get(index) or (NO_EMAIL_SUMMARY if not todays[index] else "No summary available."),
        }
        for index, mb in enumerate(mailboxes)
    ]
