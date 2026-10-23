import uuid
from datetime import datetime, timezone

from database.db import feedback_col

MAX_LENGTH = 8000
CATEGORIES = ("bug", "idea", "general")


def submit_feedback(user_id: str, message, category) -> dict | None:
    text = str(message or "").strip()
    if not text or len(text) > MAX_LENGTH:
        return None
    category = str(category or "general").strip().lower()
    doc = {
        "_id": str(uuid.uuid4()),
        "user_id": user_id,
        "message": text,
        "category": category if category in CATEGORIES else "general",
        "created_at": datetime.now(timezone.utc),
    }
    feedback_col().insert_one(doc)
    return {"id": doc["_id"], "status": "received"}
