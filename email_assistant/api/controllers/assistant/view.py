"""HTTP layer for the conversational assistant."""

from rest_framework.decorators import api_view
from rest_framework.response import Response

from api.authentication import jwt_required
from api.emails.queries import folder_clauses
from api.http import body, error_response
from database.db import email_metadata_col
from . import services

URGENT_SUGGESTIONS = 5
TRIAGE_THRESHOLD = 10


def _answer(request):
    data = body(request)
    message = str(data.get("query") or data.get("message") or "").strip()
    if not message:
        return None, error_response("query is required")
    history = data.get("history") if isinstance(data.get("history"), list) else []
    result = services.ask(request.user_id, message, data.get("mailbox_id") or None,
                          history, data.get("timezone"))
    return result, None


@api_view(["POST"])
@jwt_required
def ask(request):
    result, failure = _answer(request)
    return failure or Response(result)


@api_view(["POST"])
@jwt_required
def chat(request):
    """The mobile app's entry point: the same answer, with `content` as well as `answer`."""
    result, failure = _answer(request)
    return failure or Response({**result, "content": result["answer"]})


@api_view(["GET"])
@jwt_required
def suggestions(request):
    """Urgent unread email, plus a nudge when the inbox is piling up."""
    unread = {"$and": [*folder_clauses(request.user_id, "inbox"), {"read": False}]}
    urgent = email_metadata_col().find(
        {"$and": [unread, {"priority": "high"}]},
        {"from_name": 1, "from_email": 1, "subject": 1},
    ).sort("date", -1).limit(URGENT_SUGGESTIONS)
    items = [
        {
            "id": doc["_id"],
            "title": f"Urgent from {doc.get('from_name') or doc.get('from_email', '')}",
            "description": doc.get("subject", ""),
            "urgency": "high",
            "action_label": "View & Respond",
            "type": "view",
            "email_id": doc["_id"],
        }
        for doc in urgent
    ]
    unread_count = email_metadata_col().count_documents(unread)
    if unread_count > TRIAGE_THRESHOLD:
        items.append({
            "id": "triage",
            "title": f"{unread_count} unread emails",
            "description": "Ask me to summarize or prioritize your inbox.",
            "urgency": "medium",
            "action_label": "Prioritize Inbox",
            "type": "chat",
        })
    return Response(items)
