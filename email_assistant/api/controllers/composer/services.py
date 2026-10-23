import re

from api.controllers.settings.services import get_user_preferences_prompt
from api.emails.queries import SENT
from api.utils.llm import chat, parse_json_value
from database.db import email_metadata_col

REWRITE_INSTRUCTIONS = {
    "shorten": "Make this email more concise while preserving all key points.",
    "polish": "Improve the clarity, flow, and professionalism of this email.",
    "rewrite": "Rewrite this email with a fresh approach while keeping the same message.",
}


def _style_note(user_id: str) -> str:
    prefs = get_user_preferences_prompt(user_id)
    return f"\n{prefs}\nHonour the user's preferred draft style.\n" if prefs else ""


def generate_draft(user_id: str, to: str, subject: str, context: str, tone: str, sender_name: str) -> str:
    signer = sender_name.strip() or "the sender"
    return chat(
        system_prompt=(
            f"You are an email drafting assistant. Write an email in a {tone or 'formal'} tone. "
            f'Sign off as "{signer}" — never write placeholders such as [Your Name]. '
            "Return ONLY the email body (no subject line, no metadata)." + _style_note(user_id)
        ),
        user_message=f"To: {to}\nSubject: {subject}\nContext/instructions: {context}",
        temperature=0.7,
    ).strip()


def rewrite(text: str, action: str, target_language: str | None) -> str:
    if action == "translate":
        instruction = f"Translate this email to {target_language or 'English'} while keeping the tone."
    else:
        instruction = REWRITE_INSTRUCTIONS.get(action, REWRITE_INSTRUCTIONS["polish"])
    return chat(
        system_prompt=f"You are an email editing assistant. {instruction} Return ONLY the rewritten email body.",
        user_message=text,
        temperature=0.6,
    ).strip()


def proofread(text: str) -> list[dict]:
    raw = chat(
        system_prompt=(
            "You are a professional proofreader. Find grammar, tone, clarity, style and wordiness issues. "
            'Return ONLY a JSON array of {"type": "grammar|tone|clarity|style|wordiness", '
            '"severity": "error|warning|suggestion", "original": str, "suggestion": str, "explanation": str}. '
            "Return [] when there are no issues."
        ),
        user_message=text,
        temperature=0.3,
    )
    issues = parse_json_value(raw)
    if not isinstance(issues, list):
        return []
    return [{**issue, "id": f"pr-{i}"} for i, issue in enumerate(issues) if isinstance(issue, dict)]


def contact_intelligence(user_id: str, email_address: str) -> dict | None:
    query = {
        "user_id": user_id,
        "state": {"$ne": SENT},
        "from_email": {"$regex": f"^{re.escape(email_address.strip())}$", "$options": "i"},
    }
    col = email_metadata_col()
    total = col.count_documents(query)
    if not total:
        return None
    recent = list(col.find(query, {"from_name": 1, "subject": 1, "date": 1}).sort("date", -1).limit(5))
    return {
        "email": email_address,
        "name": next((doc.get("from_name") for doc in recent if doc.get("from_name")), ""),
        "total_emails": total,
        "last_contact": recent[0].get("date"),
        "recent_subjects": [doc.get("subject", "") for doc in recent],
    }
