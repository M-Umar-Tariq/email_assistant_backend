from rest_framework import status
from rest_framework.decorators import api_view
from rest_framework.response import Response

from api.authentication import admin_required
from api.http import body, error_response, query_int, query_str
from . import services


def _paging(request) -> tuple[int, int]:
    return query_int(request, "page", 1, minimum=1), query_int(request, "limit", 20, minimum=1, maximum=100)


@api_view(["GET"])
@admin_required
def stats(request):
    return Response(services.get_stats())


@api_view(["GET"])
@admin_required
def recent_activity(request):
    return Response(services.get_recent_activity(query_int(request, "limit", 30, minimum=1, maximum=100)))


@api_view(["GET"])
@admin_required
def feedback_list(request):
    return Response(services.list_feedback(query_str(request, "q"), query_str(request, "category"), *_paging(request)))


@api_view(["GET"])
@admin_required
def mailboxes_list(request):
    return Response(services.list_all_mailboxes(query_str(request, "q"), query_str(request, "sync_status"), *_paging(request)))


@api_view(["GET"])
@admin_required
def users_list(request):
    return Response(services.list_users(query_str(request, "q"), *_paging(request)))


@api_view(["GET", "PATCH", "DELETE"])
@admin_required
def user_detail(request, user_id: str):
    if request.method == "GET":
        detail = services.get_user_detail(user_id)
        return Response(detail) if detail else error_response("User not found", status.HTTP_404_NOT_FOUND)

    if request.method == "DELETE":
        if user_id == request.user_id:
            return error_response("You cannot delete your own account from the admin panel.")
        if not services.delete_user(user_id):
            return error_response("User not found", status.HTTP_404_NOT_FOUND)
        return Response({"deleted": True})

    changes = {key: value for key, value in body(request).items() if key in ("disabled", "is_admin")}
    if not changes:
        return error_response("Provide `disabled` and/or `is_admin`")
    if any(not isinstance(value, bool) for value in changes.values()):
        return error_response("`disabled` and `is_admin` must be booleans")
    if user_id == request.user_id and (changes.get("disabled") or changes.get("is_admin") is False):
        return error_response("You cannot disable or demote your own account.")
    user = services.patch_user(user_id, changes)
    return Response({"user": user}) if user else error_response("User not found", status.HTTP_404_NOT_FOUND)
