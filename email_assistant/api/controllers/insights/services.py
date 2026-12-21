
"""Analytics services for email statistics and metrics."""

from datetime import datetime, timedelta, timezone

from api.controllers.insights import dal
from api.controllers.settings.services import get_settings


# --------------------------------------------------
# Calculate Percentage Change
# --------------------------------------------------

def _pct_change(old: int, new: int) -> str:

    if old == 0:
        if new > 0:
            return "+100%"
        return "0%"

    change = (new - old) / old * 100

    sign = "+" if change >= 0 else ""

    return f"{sign}{change:.0f}%"


# --------------------------------------------------
# Email Overview
# --------------------------------------------------

def get_overview(
    user_id: str,
    days: int,
    mailbox_id: str | None = None,
) -> dict:

    now = datetime.now(timezone.utc)

    # Current and previous periods
    start = now - timedelta(days=days)
    previous_start = now - timedelta(days=2 * days)

    # Count received emails
    current = dal.count_received(
        user_id, mailbox_id, start
    )

    previous = dal.count_received(
        user_id, mailbox_id, previous_start, start
    )

    # Calculate percentage change
    change = _pct_change(previous, current)

    return {
        "total_received": current,
        "received_change": change,
        "period_days": days,
    }


# --------------------------------------------------
# Daily Email Volume
# --------------------------------------------------

def get_volume(
    user_id: str,
    days: int,
    mailbox_id: str | None = None,
) -> list[dict]:

    now = datetime.now(timezone.utc)

    # Start from midnight of the first day
    first_day = (
        now - timedelta(days=days - 1)
    ).replace(
        hour=0,
        minute=0,
        second=0,
        microsecond=0,
    )

    # Get daily email counts
    by_day = dal.aggregate_daily_volume(
        user_id,
        mailbox_id,
        first_day,
    )

    volume = []

    # Generate results for every day
    for offset in range(days):
        day = first_day + timedelta(days=offset)

        date_key = day.strftime("%Y-%m-%d")
        day_name = day.strftime("%a")

        received = by_day.get(date_key, 0)

        volume.append({
            "date": day_name,
            "received": received,
        })

    return volume


# --------------------------------------------------
# Top Email Senders
# --------------------------------------------------

def get_top_senders(
    user_id: str,
    limit: int,
    mailbox_id: str | None = None,
) -> list[dict]:

    senders = dal.aggregate_top_senders(
        user_id,
        limit,
        mailbox_id,
    )

    return senders


# --------------------------------------------------
# Email Categories
# --------------------------------------------------

def get_categories(
    user_id: str,
    days: int,
    mailbox_id: str | None = None,
) -> list[dict]:
    """Count how often each configured AI label was applied."""

    # Get user's AI label rules
    settings = get_settings(user_id)
    rules = settings["ai_label_rules"]

    # Map lowercase label names to original names
    names = {}

    for rule in rules:
        name = rule.get("name")

        if name:
            names[rule["name"].lower()] = rule["name"]

    if not names:
        return []

    # Calculate start date
    start = datetime.now(timezone.utc) - timedelta(days=days)

    # Get label counts from database
    rows = dal.aggregate_label_counts(
        user_id,
        mailbox_id,
        start,
    )

    categories = []

    for row in rows:
        label_id = row["_id"]

        if label_id in names:
            categories.append({
                "name": names[label_id],
                "value": row["count"],
            })

    return categories


# --------------------------------------------------
# Email Metrics
# --------------------------------------------------

def get_metrics(
    user_id: str,
    days: int = 7,
    mailbox_id: str | None = None,
) -> dict:

    now = datetime.now(timezone.utc)

    # Current and previous periods
    start = now - timedelta(days=days)
    previous_start = now - timedelta(days=2 * days)

    # Received emails
    current_received = dal.count_received(
        user_id, mailbox_id, start
    )

    previous_received = dal.count_received(
        user_id, mailbox_id, previous_start, start
    )

    # Unread emails during each period
    current_unread = dal.count_unread_received(
        user_id, mailbox_id, start
    )

    previous_unread = dal.count_unread_received(
        user_id, mailbox_id, previous_start, start
    )

    # Distinct senders
    senders_now = dal.count_distinct_senders(
        user_id, mailbox_id, start
    )

    senders_before = dal.count_distinct_senders(
        user_id, mailbox_id, previous_start, start
    )

    # Total email metrics
    total_emails = dal.count_received(
        user_id, mailbox_id
    )

    unread = dal.count_inbox_unread(
        user_id, mailbox_id
    )

    # Fall back to all-time senders if current period has none
    active_contacts = (
        senders_now
        or dal.count_distinct_senders(user_id, mailbox_id)
    )

    # Percentage changes
    total_emails_change = _pct_change(
        previous_received, current_received
    )

    unread_change = _pct_change(
        previous_unread, current_unread
    )

    active_contacts_change = _pct_change(
        senders_before, senders_now
    )

    return {
        "total_emails": total_emails,
        "unread": unread,
        "active_contacts": active_contacts,
        "total_emails_change": total_emails_change,
        "unread_change": unread_change,
        "active_contacts_change": active_contacts_change,
    }



"""Services for daily email briefings and AI summaries."""

from datetime import datetime, timezone

from api.controllers.calendar.services import today_meeting_stats
from api.controllers.insights import dal
from api.controllers.settings.services import get_user_preferences_prompt
from api.controllers.assistant.llm import chat_json
from api.prompts import BRIEFING_JSON, BRIEFING_PRIORITY_NOTE, BRIEFING_PROMPT


# --------------------------------------------------
# Constants
# --------------------------------------------------

NO_EMAIL_SUMMARY = "No emails received today."
BRIEFING_EMAIL_LIMIT = 15


# --------------------------------------------------
# Get Daily Briefing
# --------------------------------------------------

def get_briefing(
    user_id: str,
    mailbox_id: str | None = None,
) -> dict:

    # Get current UTC time
    now = datetime.now(timezone.utc)

    # Get today's meeting statistics
    meetings = today_meeting_stats(
        user_id,
        mailbox_id,
    )

    # Get email briefing statistics
    stats = dal.get_briefing_stats(
        user_id,
        mailbox_id,
        now,
    )

    # Get user's mailboxes
    mailboxes = dal.list_mailboxes(user_id)

    mailbox_rows = []

    # Prepare statistics for each mailbox
    for mailbox in mailboxes:
        current_mailbox_id = str(mailbox["_id"])

        mailbox_stats = dal.get_mailbox_row_stats(
            user_id,
            current_mailbox_id,
            now,
        )

        mailbox_rows.append({
            "id": current_mailbox_id,
            "name": mailbox.get("name", ""),
            "email": mailbox.get("email", ""),
            "color": mailbox.get("color", "#0ea5e9"),

            **mailbox_stats,

            "synced": mailbox.get("sync_status") == "synced",
            "last_sync": mailbox.get("last_sync_at"),
            "sync_status": mailbox.get("sync_status", "pending"),
        })

    # Combine email and meeting statistics
    combined_stats = {
        **stats,
        **meetings,
    }

    return {
        "stats": combined_stats,
        "mailboxes": mailbox_rows,
    }


# --------------------------------------------------
# Generate AI Daily Briefing
# --------------------------------------------------

def generate_ai_briefing(
    user_id: str,
    mailbox_id: str | None = None,
) -> list[dict]:
    """Generate a short AI summary of today's emails for each mailbox."""

    # Step 1: Get user's mailboxes
    mailboxes = dal.list_mailboxes(
        user_id,
        mailbox_id,
    )

    now = datetime.now(timezone.utc)

    sections = []
    todays = {}

    # Step 2: Collect today's emails from each mailbox
    for index, mailbox in enumerate(mailboxes):

        current_mailbox_id = str(mailbox["_id"])

        emails = dal.find_today_mailbox_emails(
            user_id,
            current_mailbox_id,
            now,
            BRIEFING_EMAIL_LIMIT,
        )

        todays[index] = emails

        # Skip prompt section if no emails exist
        if not emails:
            continue

        # Step 3: Format email details for the AI
        email_lines = []

        for email in emails:

            sender = (
                email.get("from_name")
                or email.get("from_email")
            )

            subject = email.get("subject", "")
            priority = email.get("priority", "medium")

            read_status = (
                "Read" if email.get("read") else "Unread"
            )

            email_lines.append(
                f"  - From: {sender} | Subject: {subject} | "
                f"Priority: {priority} | {read_status}"
            )

        lines = "\n".join(email_lines)

        # Add mailbox section to the AI input
        section = (
            f"[Mailbox {index}] (ID: {mailbox['_id']}) "
            f"Name: {mailbox['name']} ({mailbox['email']}) "
            f"— {len(emails)} emails today:\n{lines}"
        )

        sections.append(section)

    # Step 4: Generate AI summaries
    summaries = {}

    if sections:

        preferences = get_user_preferences_prompt(user_id)
        system_prompt = BRIEFING_PROMPT
        if preferences:
            system_prompt += BRIEFING_PRIORITY_NOTE.format(preferences=preferences)
        system_prompt += BRIEFING_JSON

        # Combine mailbox sections
        user_message = "\n\n".join(sections)

        # Request AI-generated summaries with Flagship model
        result = chat_json(
            system_prompt,
            user_message,
            temperature=0.4,
            tier="flagship",
        )

        # Step 5: Process AI summary results
        for item in result.get("summaries") or []:

            if not isinstance(item, dict):
                continue

            if not item.get("summary"):
                continue

            raw_summary = item["summary"]

            # Convert a list of bullet points into text
            if isinstance(raw_summary, list):
                bullets = []

                for bullet in raw_summary:
                    if str(bullet).strip():

                        cleaned = str(bullet).lstrip(
                            "•- "
                        ).strip()

                        bullets.append(f"• {cleaned}")

                summary_text = "\n".join(bullets)

            else:
                summary_text = str(raw_summary).strip()

            # Store summary using mailbox index
            if item.get("index") is not None:
                index = item["index"]

                summaries[index] = summary_text
                summaries[str(index)] = summary_text

            # Also store summary using mailbox ID
            if item.get("mailbox_id"):
                summary_mailbox_id = str(
                    item["mailbox_id"]
                )

                summaries[summary_mailbox_id] = summary_text

    # Step 6: Prepare final mailbox responses
    result_rows = []

    for index, mailbox in enumerate(mailboxes):

        # Find the summary for this mailbox
        summary_text = (
            summaries.get(str(mailbox["_id"]))
            or summaries.get(index)
            or summaries.get(str(index))
            or summaries.get(index + 1)
            or summaries.get(str(index + 1))
            or (
                list(summaries.values())[0]
                if len(mailboxes) == 1 and summaries
                else None
            )
        )

        # Use fallback text when no summary exists
        if not summary_text:

            if not todays[index]:
                summary_text = NO_EMAIL_SUMMARY

            else:
                summary_text = "No summary available."

        # Prepare mailbox briefing
        result_rows.append({
            "mailbox_name": mailbox["name"],
            "mailbox_email": mailbox["email"],
            "color": mailbox.get("color", "#0ea5e9"),
            "today_count": len(todays[index]),
            "summary": summary_text,
        })

    return result_rows
