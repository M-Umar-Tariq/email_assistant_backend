
"""Services for email drafting, rewriting, and contact intelligence."""

import json

from api.controllers.compose import dal
from api.controllers.settings.services import get_user_preferences_prompt
from api.controllers.assistant.llm import chat, chat_stream
from api.prompts import (
    DRAFT_PROMPT,
    DRAFT_STYLE_NOTE,
    REWRITE_INSTRUCTIONS,
    REWRITE_PROMPT,
)


def _draft_system_prompt(user_id: str, tone: str, signer: str) -> str:
    prompt = DRAFT_PROMPT.format(tone=tone or "formal", signer=signer)
    preferences = get_user_preferences_prompt(user_id)
    if preferences:
        prompt += DRAFT_STYLE_NOTE.format(preferences=preferences)
    return prompt


def _rewrite_system_prompt(action: str) -> str:
    instruction = REWRITE_INSTRUCTIONS.get(action, REWRITE_INSTRUCTIONS["polish"])
    return REWRITE_PROMPT.format(instruction=instruction)


# --------------------------------------------------
# Generate Email Draft
# --------------------------------------------------

def generate_draft(
    user_id: str,
    to: str,
    subject: str,
    context: str,
    tone: str,
    sender_name: str,
) -> str:

    signer = sender_name.strip() or "the sender"
    system_prompt = _draft_system_prompt(user_id, tone, signer)

    # Build user message
    user_message = (
        f"To: {to}\n"
        f"Subject: {subject}\n"
        f"Context/instructions: {context}"
    )

    # Generate email using LLM with Flagship model
    draft = chat(
        system_prompt=system_prompt,
        user_message=user_message,
        temperature=0.7,
        tier="flagship",
    )

    return draft.strip()


# --------------------------------------------------
# Stream Email Draft Generation (SSE)
# --------------------------------------------------

def generate_draft_stream(
    user_id: str,
    to: str,
    subject: str,
    context: str,
    tone: str,
    sender_name: str,
):
    """Stream generated email draft token by token via SSE."""

    signer = sender_name.strip() or "the sender"
    system_prompt = _draft_system_prompt(user_id, tone, signer)

    user_message = (
        f"To: {to}\n"
        f"Subject: {subject}\n"
        f"Context/instructions: {context}"
    )

    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_message},
    ]

    full_text = []

    for token in chat_stream(messages, temperature=0.7, tier="flagship"):
        full_text.append(token)
        yield f"event: delta\ndata: {json.dumps({'text': token})}\n\n"

    done_payload = {"draft": "".join(full_text).strip()}
    yield f"event: done\ndata: {json.dumps(done_payload)}\n\n"


# --------------------------------------------------
# Rewrite Email
# --------------------------------------------------

def rewrite(
    text: str,
    action: str,
) -> str:

    system_prompt = _rewrite_system_prompt(action)

    # Rewrite email using LLM with Flagship model
    rewritten = chat(
        system_prompt=system_prompt,
        user_message=text,
        temperature=0.6,
        tier="flagship",
    )

    return rewritten.strip()


# --------------------------------------------------
# Stream Email Rewrite (SSE)
# --------------------------------------------------

def rewrite_stream(
    text: str,
    action: str,
):
    """Stream rewritten email body token by token via SSE."""

    system_prompt = _rewrite_system_prompt(action)

    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": text},
    ]

    full_text = []

    for token in chat_stream(messages, temperature=0.6, tier="flagship"):
        full_text.append(token)
        yield f"event: delta\ndata: {json.dumps({'text': token})}\n\n"

    done_payload = {"rewritten": "".join(full_text).strip()}
    yield f"event: done\ndata: {json.dumps(done_payload)}\n\n"


# --------------------------------------------------
# Get Contact Intelligence
# --------------------------------------------------

def contact_intelligence(
    user_id: str,
    email_address: str,
) -> dict | None:

    # Fetch contact's email history
    total, recent = dal.fetch_contact_emails(
        user_id,
        email_address,
    )

    # Return None if no emails exist
    if not total:
        return None

    # Find contact's name from recent emails
    contact_name = ""

    for email in recent:
        name = email.get("from_name")

        if name:
            contact_name = name
            break

    # Extract recent email subjects
    recent_subjects = []

    for email in recent:
        recent_subjects.append(
            email.get("subject", "")
        )

    # Return contact information
    return {
        "email": email_address,
        "name": contact_name,
        "total_emails": total,
        "last_contact": recent[0].get("date"),
        "recent_subjects": recent_subjects,
    }
