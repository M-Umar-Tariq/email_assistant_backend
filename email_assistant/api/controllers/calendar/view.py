from rest_framework import status
from rest_framework.decorators import api_view
from rest_framework.response import Response

from api.authentication import jwt_required
from api.http import body, error_response, query_str
from . import services


@api_view(["GET", "POST"])
@jwt_required
def meeting_list_create(request):
    if request.method == "GET":
        meetings = services.list_meetings(
            request.user_id,
            query_str(request, "start_date"),
            query_str(request, "end_date"),
            query_str(request, "mailbox_id"),
        )
        return Response({"meetings": meetings})

    meeting, overlaps = services.create_meeting(request.user_id, body(request))
    if not meeting:
        return error_response("Invalid start/end times")
    return Response(
        {"meeting": meeting, "overlapping_titles": overlaps, "has_overlap": bool(overlaps)},
        status=status.HTTP_201_CREATED,
    )


@api_view(["PATCH", "DELETE"])
@jwt_required
def meeting_detail(request, meeting_id):
    if request.method == "DELETE":
        if not services.delete_meeting(request.user_id, meeting_id):
            return error_response("Meeting not found", status.HTTP_404_NOT_FOUND)
        return Response(status=status.HTTP_204_NO_CONTENT)

    meeting, problem = services.update_meeting(request.user_id, meeting_id, body(request))
    if problem:
        not_found = problem == "Meeting not found"
        return error_response(problem, status.HTTP_404_NOT_FOUND if not_found else status.HTTP_400_BAD_REQUEST)
    return Response({"meeting": meeting})
