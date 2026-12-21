
"""Services for submitting user feedback."""

import uuid
from datetime import datetime, timezone

from api.controllers.feedback import dal


# --------------------------------------------------
# Constants
# --------------------------------------------------

MAX_LENGTH = 8000
CATEGORIES = ("bug", "idea", "general")


# --------------------------------------------------
# Submit User Feedback
# --------------------------------------------------

def submit_feedback(
    user_id: str,
    message,
    category,
) -> dict | None:

    # Clean feedback message
    text = str(message or "").strip()

    # Validate message length
    if not text or len(text) > MAX_LENGTH:
        return None

    # Normalize feedback category
    category = str(
        category or "general"
    ).strip().lower()

    # Use default category if invalid
    if category not in CATEGORIES:
        category = "general"

    # Prepare feedback document
    feedback = {
        "_id": str(uuid.uuid4()),
        "user_id": user_id,
        "message": text,
        "category": category,
        "created_at": datetime.now(timezone.utc),
    }

    # Save feedback in database
    dal.insert_feedback(feedback)

    # Return submission confirmation
    return {
        "id": feedback["_id"],
        "status": "received",
    }
