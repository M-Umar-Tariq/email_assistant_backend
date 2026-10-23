from rest_framework.decorators import api_view
from rest_framework.response import Response

from api.authentication import jwt_required
from api.http import query_int, query_str
from . import services


def _days(request) -> int:
    return query_int(request, "days", 7, minimum=1, maximum=365)


@api_view(["GET"])
@jwt_required
def overview(request):
    return Response(services.get_overview(request.user_id, _days(request), query_str(request, "mailbox_id")))


@api_view(["GET"])
@jwt_required
def volume(request):
    return Response(services.get_volume(request.user_id, _days(request), query_str(request, "mailbox_id")))


@api_view(["GET"])
@jwt_required
def top_senders(request):
    limit = query_int(request, "limit", 10, minimum=1, maximum=100)
    return Response(services.get_top_senders(request.user_id, limit, query_str(request, "mailbox_id")))


@api_view(["GET"])
@jwt_required
def categories(request):
    return Response(services.get_categories(request.user_id, _days(request), query_str(request, "mailbox_id")))


@api_view(["GET"])
@jwt_required
def metrics(request):
    return Response(services.get_metrics(request.user_id, _days(request), query_str(request, "mailbox_id")))
