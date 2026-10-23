"""HTTP layer for carrying out actions the user approved."""

from rest_framework.decorators import api_view
from rest_framework.response import Response

from api.authentication import jwt_required
from api.http import body, error_response
from . import services


@api_view(["POST"])
@jwt_required
def execute(request):
    action = body(request)
    if not action.get("type"):
        return error_response("action data with 'type' is required")
    return Response(services.execute_action(request.user_id, action))


@api_view(["POST"])
@jwt_required
def reject(request, action_id):
    return Response({"id": action_id, "status": "rejected"})
