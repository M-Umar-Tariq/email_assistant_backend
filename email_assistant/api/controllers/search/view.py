from rest_framework.decorators import api_view
from rest_framework.response import Response

from api.authentication import jwt_required
from api.http import error_response, query_int, query_str
from . import services


@api_view(["GET"])
@jwt_required
def search(request):
    query = (request.query_params.get("q") or "").strip()
    if not query:
        return error_response("q param is required")
    limit = query_int(request, "limit", 20, minimum=1, maximum=50)
    return Response(services.search_emails(request.user_id, query, query_str(request, "mailbox_id"), limit))
