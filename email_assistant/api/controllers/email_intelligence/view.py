from rest_framework import status
from rest_framework.decorators import api_view
from rest_framework.response import Response

from api.authentication import jwt_required
from api.http import body, error_response, query_bool
from . import services

SUGGESTED_QUESTIONS = [
    "Summarize today's emails",
    "What are my open action items?",
    "Who is waiting on my response?",
    "Show me my unread important emails",
    "Which emails have attachments this week?",
    "Draft a reply to my latest email",
]


@api_view(["POST"])
@jwt_required
def ask_about_email(request, email_id):
    query = str(body(request).get("query") or "").strip()
    if not query:
        return error_response("query is required")
    result = services.ask_about_email(request.user_id, email_id, query)
    return Response(result) if result else error_response("Email not found", status.HTTP_404_NOT_FOUND)


@api_view(["GET"])
@jwt_required
def instant_replies(request, email_id):
    replies = services.instant_replies(request.user_id, email_id)
    return Response(replies) if replies is not None else error_response("Email not found", status.HTTP_404_NOT_FOUND)


@api_view(["GET"])
@jwt_required
def thread_summary(request, email_id):
    result = services.thread_summary(request.user_id, email_id, force=bool(query_bool(request, "force")))
    return Response(result) if result else error_response("Email not found", status.HTTP_404_NOT_FOUND)


@api_view(["POST"])
@jwt_required
def inbox_filter(request):
    data = body(request)
    query = str(data.get("query") or "").strip()
    if not query:
        return error_response("query is required")
    return Response(services.build_inbox_filter(query, data.get("timezone")))


@api_view(["GET"])
@jwt_required
def suggested_questions(request):
    return Response(SUGGESTED_QUESTIONS)
