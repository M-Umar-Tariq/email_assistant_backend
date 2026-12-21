
"""Services for generating user profiles from email activity.

Profiles contain communication styles, key contacts, interests,
work patterns, personality traits, and response preferences.

Profiles are cached per mailbox scope for 24 hours.
"""

import logging
from datetime import datetime, timedelta, timezone

from api.controllers.assistant import dal
from api.controllers.mail.queries import SENT
from api.controllers.assistant.llm import chat_json
from api.prompts import PROFILE_ANALYSIS_INSTRUCTIONS, PROFILE_SYSTEM_PROMPT


# --------------------------------------------------
# Logger
# --------------------------------------------------

logger = logging.getLogger(__name__)


# --------------------------------------------------
# Constants
# --------------------------------------------------

PROFILE_TTL = timedelta(hours=24)

ALL_SCOPE = "__all__"


# --------------------------------------------------
# Default Empty Profile
# --------------------------------------------------

EMPTY_PROFILE = {
    "communication_style": {
        "tone": "Not enough data yet",
        "formality": "unknown",
        "avg_length": "unknown",
        "greeting_pattern": "",
        "sign_off_pattern": "",
    },

    "key_contacts": [],

    "topics_and_interests": [],

    "work_patterns": {
        "peak_hours": "Not enough data",
        "communication_style": "Not enough data",
        "priorities": "Not enough data",
    },

    "personality_traits": [],

    "response_preferences": {
        "urgency_handling": "Not enough data",
        "delegation_style": "Not enough data",
    },
}


# ==================================================
# GET USER PROFILE
# ==================================================

def get_profile(
    user_id: str,
    mailbox_id: str | None = None,
    force_rebuild: bool = False,
) -> dict:

    # Step 1: Determine profile scope
    scope = mailbox_id or ALL_SCOPE

    # Step 2: Check cached profile unless rebuilding
    if not force_rebuild:

        cached_doc = dal.find_cached_profile(
            user_id
        )

        # Get profile for the selected mailbox scope
        cached = (
            (cached_doc or {})
            .get("scopes", {})
            .get(scope)
        )

        # Check cache expiration
        if cached and cached.get("expires_at"):

            now = datetime.now(timezone.utc)

            if cached["expires_at"] > now:
                return _public(
                    user_id,
                    cached,
                )

    # Step 3: Generate a new profile
    return _build(
        user_id,
        mailbox_id,
        scope,
    )


# ==================================================
# PREPARE EMAIL SAMPLES FOR AI
# ==================================================

def _samples(
    user_id: str,
    mailbox_id: str | None,
) -> str:
    """Convert sample emails and replies into text for AI analysis."""

    # Step 1: Fetch up to 40 sample emails
    docs = dal.find_sample_emails(
        user_id,
        mailbox_id,
        limit=40,
    )

    lines = []

    # Step 2: Process each email
    for doc in docs:

        # Get recipient email addresses
        recipients = []

        for recipient in doc.get("to") or []:

            if isinstance(recipient, dict):
                recipients.append(
                    recipient.get("email", "")
                )

        to = ", ".join(recipients)

        # Determine whether email was sent or received
        direction = (
            "SENT"
            if doc.get("state") == SENT
            else "RECEIVED"
        )

        # Get email preview
        preview = (
            doc.get("preview") or ""
        )[:300]

        # Format email information
        email_text = (
            f"{direction} From: {doc.get('from_name', '')} <{doc.get('from_email', '')}> "
            f"→ {to}\n"
            f"Subject: {doc.get('subject', '')}\n"
            f"Date: {doc.get('date')}\n"
            f"{preview}"
        )

        lines.append(email_text)

        # Step 3: Include the last two sent replies
        sent_replies = (
            doc.get("sent_replies") or []
        )[-2:]

        for reply in sent_replies:

            reply_body = (
                reply.get("body") or ""
            )[:300]

            lines.append(
                f"SENT REPLY: {reply_body}"
            )

    # Step 4: Separate samples with ---
    return "\n---\n".join(lines)


# ==================================================
# BUILD AI USER PROFILE
# ==================================================

def _build(
    user_id: str,
    mailbox_id: str | None,
    scope: str,
) -> dict:

    # Step 1: Get email statistics
    stats = dal.profile_statistics(
        user_id,
        mailbox_id,
    )

    # Start with default profile
    profile = dict(EMPTY_PROFILE)

    # Step 2: Generate AI profile if email data exists
    if stats["total"]:

        # Format top contacts
        senders = "\n".join(
            f"- {sender['name']} <{sender['email']}>: {sender['count']} emails"
            for sender in stats["top_senders"]
        )

        # Step 3: Analyze user emails with AI
        try:

            user_prompt = (
                f"{PROFILE_ANALYSIS_INSTRUCTIONS}\n\n"
                f"STATISTICS: {stats['total']} emails, "
                f"{stats['unread']} unread, "
                f"{stats['starred']} starred.\n"
                f"TOP CONTACTS:\n{senders}\n\n"
                f"SAMPLES:\n{_samples(user_id, mailbox_id)}"
            )

            # Generate structured profile with Flagship model
            analysed = chat_json(
                PROFILE_SYSTEM_PROMPT,
                user_prompt,
                temperature=0.3,
                tier="flagship",
            )

            # Step 4: Update only supported profile fields
            profile.update({
                key: analysed[key]
                for key in EMPTY_PROFILE
                if key in analysed
            })

        except Exception as exc:

            # Log AI analysis errors
            logger.warning(
                "Profile analysis failed for %s: %s",
                user_id,
                exc,
            )

    # Step 5: Get profile creation time
    now = datetime.now(timezone.utc)

    # Step 6: Determine cache expiration
    if stats["total"]:
        cache_duration = PROFILE_TTL
    else:
        cache_duration = timedelta(hours=1)

    # Step 7: Prepare profile for database storage
    stored = {
        **profile,
        "email_count_analyzed": stats["total"],
        "built_at": now,
        "expires_at": now + cache_duration,
    }

    # Step 8: Save profile in MongoDB cache
    dal.save_cached_profile(
        user_id,
        scope,
        stored,
    )

    # Step 9: Return public profile
    return _public(
        user_id,
        stored,
    )


# ==================================================
# FORMAT PROFILE RESPONSE
# ==================================================

def _public(
    user_id: str,
    stored: dict,
) -> dict:
    """Prepare profile data for the API without exposing cache expiration."""

    # Remove expiration timestamp from response
    result = {
        key: value
        for key, value in stored.items()
        if key != "expires_at"
    }

    # Include user ID
    result["user_id"] = user_id

    return result
