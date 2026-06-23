from datetime import datetime, timezone, timedelta

from database.db import email_metadata_col, mailboxes_col
from api.controllers.calendar.services import get_today_meeting_stats
from api.utils.llm import chat_json
from api.utils.qdrant_helpers import get_emails_content_batch


def get_briefing(user_id: str, mailbox_id: str | None = None) -> dict:
    now = datetime.now(timezone.utc)
    start_of_day = now.replace(hour=0, minute=0, second=0, microsecond=0)

    base_email_query = {"user_id": user_id}
    if mailbox_id:
        base_email_query["mailbox_id"] = mailbox_id

    unread_count = email_metadata_col().count_documents({
        **base_email_query, "read": False, "archived": False, "trashed": False,
    })

    # Get today's emails from MongoDB (use original_date to avoid
    # thread-bumped old emails appearing as today's)
    today_docs = list(email_metadata_col().find({
        **base_email_query,
        "$or": [
            {"original_date": {"$gte": start_of_day}},
            {"original_date": None, "date": {"$gte": start_of_day}},
        ],
        "archived": False,
        "trashed": False,
    }).sort("date", -1).limit(30))

    # Batch-fetch content from Qdrant for all unique IDs
    all_ids = list({str(d["_id"]) for d in today_docs})
    content_map = get_emails_content_batch(all_ids, user_id)

    high_priority = 0
    for doc in today_docs:
        eid = str(doc["_id"])
        content = content_map.get(eid, {})
        if content.get("priority") == "high":
            high_priority += 1

    mailboxes = list(mailboxes_col().find({"user_id": user_id}))
    if mailbox_id:
        mailboxes = [mb for mb in mailboxes if str(mb.get("_id")) == mailbox_id]
    mailbox_summary = [
        {
            "id": str(mb["_id"]),
            "name": mb["name"],
            "email": mb["email"],
            "color": mb.get("color", ""),
            "unread": email_metadata_col().count_documents({
                "user_id": user_id,
                "mailbox_id": str(mb["_id"]),
                "read": False, "archived": False, "trashed": False,
            }),
            "synced": mb.get("sync_status") == "synced",
            "last_sync": mb.get("last_sync_at"),
            "sync_status": mb.get("sync_status", ""),
        }
        for mb in mailboxes
    ]

    mtg_stats = get_today_meeting_stats(user_id, mailbox_id=mailbox_id)

    return {
        "stats": {
            "unread_total": unread_count,
            "high_priority": high_priority,
            "meetings_today_count": mtg_stats["meetings_today_count"],
            "meetings_today_conflicts": mtg_stats["meetings_today_conflicts"],
            "next_meeting": mtg_stats["next_meeting"],
        },
        "mailboxes": mailbox_summary,
    }


def generate_ai_briefing(user_id: str, mailbox_id: str | None = None) -> list[dict]:
    """Generate per-mailbox AI summaries for today's emails only."""
    now = datetime.now(timezone.utc)
    start_of_day = now.replace(hour=0, minute=0, second=0, microsecond=0)

    mailboxes = list(mailboxes_col().find({"user_id": user_id}))
    if mailbox_id:
        mailboxes = [mb for mb in mailboxes if str(mb.get("_id")) == mailbox_id]
    if not mailboxes:
        return []

    base_query: dict = {"user_id": user_id}
    if mailbox_id:
        base_query["mailbox_id"] = mailbox_id

    today_docs = list(email_metadata_col().find({
        **base_query,
        "date": {"$gte": start_of_day},
        "archived": False,
        "trashed": False,
    }).sort("date", -1).limit(50))

    if not today_docs:
        return [
            {
                "mailbox_name": mb["name"],
                "mailbox_email": mb["email"],
                "color": mb.get("color", "#0ea5e9"),
                "today_count": 0,
                "summary": "No emails received today.",
            }
            for mb in mailboxes
        ]

    all_ids = [str(d["_id"]) for d in today_docs]
    content_map = get_emails_content_batch(all_ids, user_id)

    mailbox_map = {str(mb["_id"]): mb for mb in mailboxes}
    grouped: dict[str, list[dict]] = {}
    for doc in today_docs:
        mb_id = doc.get("mailbox_id", "")
        if mb_id not in grouped:
            grouped[mb_id] = []
        eid = str(doc["_id"])
        content = content_map.get(eid, {})
        grouped[mb_id].append({
            "subject": content.get("subject", "No subject"),
            "from": content.get("from_name") or content.get("from_email", "Unknown"),
            "preview": (content.get("preview", "") or "")[:120],
            "priority": content.get("priority", "medium"),
            "read": doc.get("read", False),
        })

    sections = []
    mailbox_order = []
    for idx, (mb_id, emails) in enumerate(grouped.items()):
        mb = mailbox_map.get(mb_id)
        if not mb:
            continue
        mailbox_order.append({
            "id": mb_id,
            "idx": idx,
            "name": mb["name"],
            "email": mb["email"],
            "color": mb.get("color", "#0ea5e9"),
            "count": len(emails),
        })
        email_lines = "\n".join(
            f"  - From: {e['from']} | Subject: {e['subject']} | Priority: {e['priority']} | {'Read' if e['read'] else 'Unread'}"
            for e in emails[:15]
        )
        sections.append(
            f"[{idx}] Mailbox: {mb['name']} ({mb['email']}) — {len(emails)} emails today:\n{email_lines}"
        )

    if not sections:
        return []

    prompt = "\n\n".join(sections)

    from api.controllers.settings.services import get_user_preferences_prompt
    user_prefs = get_user_preferences_prompt(user_id)
    prefs_hint = f"\n{user_prefs}\nPrioritise items the user marked as important.\n" if user_prefs else ""

    llm_result = chat_json(
        system_prompt=(
            "You are a smart email assistant. Analyze today's emails for each mailbox separately. "
            + prefs_hint +
            'Return JSON: {"summaries": [{"index": 0, "mailbox": "exact mailbox name", "summary": "2-3 bullet points"}]}. '
            "Use the numeric index shown in brackets (e.g. [0], [1]) as the `index` field. "
            "Each summary must have 2-3 concise bullet points using the • character. "
            "Mention specific senders and subjects. Be actionable and specific. "
            "If a mailbox only has routine emails, summarize briefly."
        ),
        user_message=prompt,
        temperature=0.4,
    )

    summaries = llm_result.get("summaries", [])

    # Build lookup by index (most reliable) with name/email fallbacks
    summary_by_idx: dict[int, str] = {}
    summary_by_name: dict[str, str] = {}
    for s in summaries:
        txt = s.get("summary", "")
        if not txt:
            continue
        raw_idx = s.get("index")
        if isinstance(raw_idx, int):
            summary_by_idx[raw_idx] = txt
        name_key = (s.get("mailbox") or "").strip().lower()
        if name_key:
            summary_by_name[name_key] = txt

    def _resolve_summary(info: dict) -> str:
        # 1. Match by index (most reliable)
        if info["idx"] in summary_by_idx:
            return summary_by_idx[info["idx"]]
        # 2. Case-insensitive exact name match
        name_lower = info["name"].strip().lower()
        if name_lower in summary_by_name:
            return summary_by_name[name_lower]
        # 3. Partial match: LLM name contains our name or vice versa
        for llm_name, txt in summary_by_name.items():
            if name_lower in llm_name or llm_name in name_lower:
                return txt
        # 4. Email substring match
        email_lower = info["email"].strip().lower()
        for llm_name, txt in summary_by_name.items():
            if email_lower in llm_name:
                return txt
        return "No summary available."

    result = []
    for info in mailbox_order:
        result.append({
            "mailbox_name": info["name"],
            "mailbox_email": info["email"],
            "color": info["color"],
            "today_count": info["count"],
            "summary": _resolve_summary(info),
        })

    for mb in mailboxes:
        mb_id = str(mb["_id"])
        if mb_id not in grouped:
            result.append({
                "mailbox_name": mb["name"],
                "mailbox_email": mb["email"],
                "color": mb.get("color", "#0ea5e9"),
                "today_count": 0,
                "summary": "No emails received today.",
            })

    return result
