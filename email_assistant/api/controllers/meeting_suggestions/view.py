"""HTTP layer for detected-meeting suggestions."""

from rest_framework import status
from rest_framework.decorators import api_view
from rest_framework.response import Response

from api.authentication import jwt_required
from api.http import error_response, query_str
from . import services


@api_view(["GET"])
@jwt_required
def emails_with_meetings(request):
    return Response(services.list_emails_with_meetings(
        request.user_id, query_str(request, "mailbox_id"), query_str(request, "status"),
    ))


@api_view(["POST"])
@jwt_required
def add_meeting(request, email_id):
    result = services.add_to_calendar(request.user_id, email_id)
    if not result:
        return error_response("No detected meeting on this email", status.HTTP_404_NOT_FOUND)
    return Response(result, status=status.HTTP_201_CREATED)


@api_view(["POST"])
@jwt_required
def dismiss_meeting(request, email_id):
    email = services.dismiss(request.user_id, email_id)
    return Response(email) if email else error_response("Email not found", status.HTTP_404_NOT_FOUND)
