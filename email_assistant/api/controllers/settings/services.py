from datetime import datetime, timezone

from api.emails.queries import folder_query
from database.db import email_metadata_col, user_settings_col

DEFAULT_SETTINGS = {
    "daily_briefing": True,
    "slack_digest": False,
    "critical_alerts": True,
    "ai_suggestions": True,
    "auto_labeling": True,
    "thread_summaries": True,
    "sync_range_months": 12,
    "occupation": "",
    "important_emails_notes": "",
    "draft_style_notes": "",
    "ai_label_rules": [],
    "onboarding_completed": False,
}


def create_default_settings(user_id: str) -> None:
    user_settings_col().update_one(
        {"user_id": user_id},
        {"$setOnInsert": {"user_id": user_id, **DEFAULT_SETTINGS, "updated_at": datetime.now(timezone.utc)}},
        upsert=True,
    )


def get_settings(user_id: str) -> dict:
    doc = user_settings_col().find_one({"user_id": user_id})
    if not doc:
        create_default_settings(user_id)
        doc = user_settings_col().find_one({"user_id": user_id})
    return _serialize(doc)


def update_settings(user_id: str, data: dict) -> dict:
    create_default_settings(user_id)
    user_settings_col().update_one(
        {"user_id": user_id},
        {"$set": {**data, "updated_at": datetime.now(timezone.utc)}},
    )
    return get_settings(user_id)


def get_label_rules(user_id: str) -> list[dict]:
    """Label rules that should be applied automatically (empty when auto-labelling is off)."""
    settings = get_settings(user_id)
    return settings["ai_label_rules"] if settings["auto_labeling"] else []


def get_user_preferences_prompt(user_id: str) -> str:
    """Plain-text block describing the user's stated preferences, for LLM system prompts."""
    settings = get_settings(user_id)
    parts: list[str] = []
    if settings["occupation"].strip():
        parts.append(f"Occupation/role: {settings['occupation'].strip()}")
    if settings["important_emails_notes"].strip():
        parts.append(f"Important emails: {settings['important_emails_notes'].strip()}")
    if settings["draft_style_notes"].strip():
        parts.append(f"Preferred draft style: {settings['draft_style_notes'].strip()}")
    rules = [f"  - {r['name']}: {r.get('instruction', '')}" for r in settings["ai_label_rules"] if r.get("name")]
    if rules:
        parts.append("Custom label rules:\n" + "\n".join(rules))
    if not parts:
        return ""
    return "USER PREFERENCES (stated by the user):\n" + "\n".join(parts)


def relabel_all_emails(user_id: str) -> None:
    """Re-run label assignment and priority classification on every inbox email."""
    from api.utils.classify import assign_labels_batch, classify_emails_batch

    rules = get_settings(user_id)["ai_label_rules"]
    col = email_metadata_col()
    docs = list(col.find(
        folder_query(user_id, "inbox"),
        {"subject": 1, "from_name": 1, "from_email": 1, "preview": 1},
    ))
    if not docs:
        return
    labels = assign_labels_batch(docs, rules) if rules else [[] for _ in docs]
    priorities = classify_emails_batch(docs, user_id=user_id)
    for doc, doc_labels, priority in zip(docs, labels, priorities):
        col.update_one({"_id": doc["_id"]}, {"$set": {"labels": doc_labels, "priority": priority}})


def count_relabel_targets(user_id: str) -> int:
    return email_metadata_col().count_documents(
        folder_query(user_id, "inbox")
    )


def _serialize(doc: dict) -> dict:
    out = {"user_id": doc["user_id"]}
    for key, default in DEFAULT_SETTINGS.items():
        value = doc.get(key)
        out[key] = default if value is None else value
    if not isinstance(out["ai_label_rules"], list):
        out["ai_label_rules"] = []
    return out
