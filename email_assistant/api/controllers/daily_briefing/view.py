from rest_framework.decorators import api_view
from rest_framework.response import Response

from api.authentication import jwt_required
from api.http import query_str
from . import services


@api_view(["GET"])
@jwt_required
def briefing(request):
    return Response(services.get_briefing(request.user_id, query_str(request, "mailbox_id")))


@api_view(["GET"])
@jwt_required
def ai_briefing(request):
    return Response({"briefing": services.generate_ai_briefing(request.user_id, query_str(request, "mailbox_id"))})
