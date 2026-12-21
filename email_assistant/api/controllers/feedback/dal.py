
"""Data access layer for feedback."""

from database.db import feedback_col


# --------------------------------------------------
# Insert User Feedback
# --------------------------------------------------

def insert_feedback(doc: dict) -> None:

    # Save feedback document in MongoDB
    feedback_col().insert_one(doc)
