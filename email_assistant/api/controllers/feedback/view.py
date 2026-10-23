from rest_framework import status
from rest_framework.decorators import api_view
from rest_framework.response import Response

from api.authentication import jwt_required
from api.http import body, error_response
from . import services


@api_view(["POST"])
@jwt_required
def feedback_submit(request):
    data = body(request)
    result = services.submit_feedback(request.user_id, data.get("message", ""), data.get("category"))
    if not result:
        return error_response(f"Message is required (max {services.MAX_LENGTH} characters).")
    return Response(result, status=status.HTTP_201_CREATED)
