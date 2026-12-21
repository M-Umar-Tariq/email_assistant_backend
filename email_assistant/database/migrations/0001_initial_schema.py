"""Initial baseline schema definition and MongoDB index synchronization.

Ensures all collections and required unique / compound indexes exist.
"""

from database.db import (
    agent_profiles_col,
    deleted_messages_col,
    email_attachments_col,
    email_bodies_col,
    email_metadata_col,
    feedback_col,
    mailboxes_col,
    meetings_col,
    refresh_tokens_col,
    user_settings_col,
    users_col,
)


def apply_indexes() -> None:
    """Create indexes for all collections."""
    users_col().create_index("email", unique=True)
    refresh_tokens_col().create_index("token", unique=True)
    refresh_tokens_col().create_index("user_id")
    user_settings_col().create_index("user_id", unique=True)
    mailboxes_col().create_index([("user_id", 1), ("email", 1)], unique=True)
    email_metadata_col().create_index([("user_id", 1), ("mailbox_id", 1), ("date", -1)])
    email_metadata_col().create_index([("user_id", 1), ("state", 1)])
    email_bodies_col().create_index([("user_id", 1), ("email_id", 1)])
    email_attachments_col().create_index([("email_id", 1), ("index", 1)])
    deleted_messages_col().create_index([("user_id", 1), ("mailbox_id", 1), ("message_id", 1)], unique=True)
    meetings_col().create_index([("user_id", 1), ("start", 1)])
    feedback_col().create_index([("user_id", 1), ("created_at", -1)])
    agent_profiles_col().create_index("user_id", unique=True)

