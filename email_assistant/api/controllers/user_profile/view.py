"""HTTP layer for the profile learned from a user's email."""

from rest_framework.decorators import api_view
from rest_framework.response import Response

from api.authentication import jwt_required
from api.http import body, query_str
from . import services


@api_view(["GET"])
@jwt_required
def profile(request):
    return Response(services.get_profile(request.user_id, query_str(request, "mailbox_id")))


@api_view(["POST"])
@jwt_required
def build_profile(request):
    mailbox_id = str(body(request).get("mailbox_id") or "").strip() or None
    return Response(services.get_profile(request.user_id, mailbox_id, force_rebuild=True))
