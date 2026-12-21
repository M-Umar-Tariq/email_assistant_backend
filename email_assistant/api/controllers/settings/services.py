
"""Services for managing user settings and email classification."""

from api.controllers.settings import dal


# --------------------------------------------------
# Automatic Synchronization Settings
# --------------------------------------------------

# Allowed synchronization intervals in minutes
# 0 means automatic synchronization is disabled
AUTO_SYNC_CHOICES = (
    0,
    5,
    15,
    30,
    60,
    180,
    360,
    720,
    1440,
)

DEFAULT_AUTO_SYNC_MINUTES = 15


# --------------------------------------------------
# Default User Settings
# --------------------------------------------------

DEFAULT_SETTINGS = {
    # Notifications
    "daily_briefing": True,
    "slack_digest": False,
    "critical_alerts": True,

    # AI features
    "ai_suggestions": True,
    "auto_labeling": True,
    "thread_summaries": True,

    # Email synchronization
    "sync_range_months": 12,
    "auto_sync_minutes": DEFAULT_AUTO_SYNC_MINUTES,

    # User preferences
    "occupation": "",
    "important_emails_notes": "",
    "draft_style_notes": "",
    "ai_label_rules": [],

    # Onboarding
    "onboarding_completed": False,
}


# --------------------------------------------------
# Create Default Settings
# --------------------------------------------------

def create_default_settings(user_id: str) -> None:

    # Insert default settings for the user
    dal.insert_default_settings(
        user_id,
        DEFAULT_SETTINGS,
    )


# --------------------------------------------------
# Get Automatic Synchronization Interval
# --------------------------------------------------

def auto_sync_minutes(user_id: str) -> int:
    """Return the user's sync interval. Zero disables automatic sync."""

    # Get stored synchronization interval
    stored = dal.get_auto_sync_minutes_val(
        user_id
    )

    # Return stored value if supported
    if stored in AUTO_SYNC_CHOICES:
        return stored

    # Otherwise use default interval
    return DEFAULT_AUTO_SYNC_MINUTES


# --------------------------------------------------
# Get User Settings
# --------------------------------------------------

def get_settings(user_id: str) -> dict:

    # Step 1: Find user's settings
    doc = dal.find_user_settings(
        user_id
    )

    # Step 2: Create settings if they do not exist
    if not doc:

        create_default_settings(user_id)

        # Retrieve settings again
        doc = dal.find_user_settings(
            user_id
        )

    # Step 3: Format settings for API response
    return _serialize(doc)


# --------------------------------------------------
# Update User Settings
# --------------------------------------------------

def update_settings(
    user_id: str,
    data: dict,
) -> dict:

    # Step 1: Ensure default settings exist
    create_default_settings(user_id)

    # Step 2: Update settings in database
    dal.update_user_settings(
        user_id,
        data,
    )

    # Step 3: Return updated settings
    return get_settings(user_id)


# --------------------------------------------------
# Get Automatic Email Labeling Rules
# --------------------------------------------------

def get_label_rules(user_id: str) -> list[dict]:
    """Return labeling rules only when automatic labeling is enabled."""

    # Get user settings
    settings = get_settings(user_id)

    # Return empty rules when automatic labeling is disabled
    if not settings["auto_labeling"]:
        return []

    # Return configured labeling rules
    return settings["ai_label_rules"]


# --------------------------------------------------
# Build User Preferences for AI Prompts
# --------------------------------------------------

def get_user_preferences_prompt(user_id: str) -> str:
    """Build a text block describing the user's preferences for the AI."""

    # Step 1: Get user settings
    settings = get_settings(user_id)

    parts: list[str] = []

    # Step 2: Add occupation
    if settings["occupation"].strip():

        parts.append(
            f"Occupation/role: {settings['occupation'].strip()}"
        )

    # Step 3: Add important email preferences
    if settings["important_emails_notes"].strip():

        parts.append(
            f"Important emails: {settings['important_emails_notes'].strip()}"
        )

    # Step 4: Add preferred writing style
    if settings["draft_style_notes"].strip():

        parts.append(
            f"Preferred draft style: {settings['draft_style_notes'].strip()}"
        )

    # Step 5: Format custom labeling rules
    rules = []

    for rule in settings["ai_label_rules"]:

        # Skip rules without a name
        if not rule.get("name"):
            continue

        rule_text = (
            f"  - {rule['name']}: "
            f"{rule.get('instruction', '')}"
        )

        rules.append(rule_text)

    # Step 6: Add custom labeling rules to preferences
    if rules:

        parts.append(
            "Custom label rules:\n" + "\n".join(rules)
        )

    # Step 7: Return empty prompt if no preferences exist
    if not parts:
        return ""

    # Step 8: Build final AI preferences prompt
    return (
        "USER PREFERENCES (stated by the user):\n"
        + "\n".join(parts)
    )


# --------------------------------------------------
# Relabel All Inbox Emails
# --------------------------------------------------

def relabel_all_emails(user_id: str) -> None:
    """Reclassify the labels and priorities of all inbox emails."""

    # Import classification functions
    from api.controllers.assistant.classify import (
        assign_labels_batch,
        classify_emails_batch,
    )

    # Step 1: Get user's custom labeling rules
    settings = get_settings(user_id)

    rules = settings["ai_label_rules"]

    # Step 2: Fetch all inbox emails
    docs = dal.fetch_inbox_emails_for_relabel(
        user_id
    )

    # Stop if no emails exist
    if not docs:
        return

    # Step 3: Assign labels
    if rules:

        labels = assign_labels_batch(
            docs,
            rules,
        )

    else:
        # Use empty labels when no rules exist
        labels = [
            []
            for _ in docs
        ]

    # Step 4: Classify email priorities
    priorities = classify_emails_batch(
        docs,
        user_id=user_id,
    )

    # Step 5: Update labels and priorities in database
    for doc, doc_labels, priority in zip(
        docs,
        labels,
        priorities,
    ):

        dal.update_email_classification(
            doc["_id"],
            doc_labels,
            priority,
        )


# --------------------------------------------------
# Count Emails for Relabeling
# --------------------------------------------------

def count_relabel_targets(user_id: str) -> int:

    # Count inbox emails requiring reclassification
    count = dal.count_relabel_targets(
        user_id
    )

    return count


def trigger_relabel(user_id: str) -> dict:
    from api.controllers.mail.background import run_in_background
    count = count_relabel_targets(user_id)
    if count:
        run_in_background(relabel_all_emails, user_id)
        task_status = "started"
    else:
        task_status = "nothing_to_do"

    return {
        "updated": count,
        "status": task_status,
    }


# --------------------------------------------------
# Serialize User Settings
# --------------------------------------------------

def _serialize(doc: dict) -> dict:
    """Convert stored user settings into an API response."""

    # Step 1: Include user ID
    result = {
        "user_id": doc["user_id"]
    }

    # Step 2: Include all settings with defaults
    for key, default in DEFAULT_SETTINGS.items():

        value = doc.get(key)

        # Use default only when value is None
        if value is None:
            result[key] = default
        else:
            result[key] = value

    # Step 3: Ensure labeling rules are a list
    if not isinstance(result["ai_label_rules"], list):
        result["ai_label_rules"] = []

    return result
