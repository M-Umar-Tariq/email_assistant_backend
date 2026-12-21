
"""Data access layer for email composer and contact intelligence."""

import re

from api.controllers.mail.queries import SENT
from database.db import email_metadata_col


# --------------------------------------------------
# Fetch Contact Email History
# --------------------------------------------------

def fetch_contact_emails(
    user_id: str,
    email_address: str,
    limit: int = 5,
) -> tuple[int, list[dict]]:

    # Clean and escape email address for regex matching
    email = re.escape(email_address.strip())

    # Build MongoDB query
    query = {
        "user_id": user_id,
        "state": {
            "$ne": SENT
        },
        "from_email": {
            "$regex": f"^{email}$",
            "$options": "i",
        },
    }

    # Get email collection
    collection = email_metadata_col()

    # Count matching emails
    total = collection.count_documents(query)

    if not total:
        return 0, []

    # Fetch most recent matching emails
    recent_emails = (
        collection
        .find(
            query,
            {
                "from_name": 1,
                "subject": 1,
                "date": 1,
            },
        )
        .sort("date", -1)
        .limit(limit)
    )

    return total, list(recent_emails)
