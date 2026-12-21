"""HTTP layer for meeting management."""

from rest_framework.decorators import api_view
from api.controllers.authentication.jwt import jwt_required
from api.http import body, query_str
from utils.common import ResponseHelper, JSONResponse, ErrorCode, HttpStatus, messages, build_error
from . import services


# List Meetings / Create Meeting
@api_view(["GET", "POST"])
@jwt_required
def meeting_list_create(request):
    try:
        user_id = request.user_id

        if request.method == "GET":
            start_date = query_str(request, "start_date")
            end_date = query_str(request, "end_date")
            mailbox_id = query_str(request, "mailbox_id")

            meetings = services.list_meetings(
                user_id,
                start_date,
                end_date,
                mailbox_id,
            )
            response = ResponseHelper().success(
                messages.success,
                ErrorCode.success,
                {"meetings": meetings},
            )
            return JSONResponse(content=response)

        data = body(request)
        meeting, overlaps = services.create_meeting(
            user_id,
            data,
        )

        if not meeting:
            response = ResponseHelper().error(
                "Invalid start/end times",
                ErrorCode.badRequest,
            )
            return JSONResponse(content=response, status=HttpStatus.badRequest.value)

        result = {
            "meeting": meeting,
            "overlapping_titles": overlaps,
            "has_overlap": bool(overlaps),
        }
        response = ResponseHelper().success(
            messages.success,
            ErrorCode.success,
            result,
        )
        return JSONResponse(content=response, status=HttpStatus.created.value)

    except Exception as error:
        response = ResponseHelper().error(
            str(error) or messages.internalServerError,
            getattr(error, "code", ErrorCode.internalServerError),
            str(error),
        )
        return JSONResponse(content=response)


# Update Meeting / Delete Meeting
@api_view(["PATCH", "DELETE"])
@jwt_required
def meeting_detail(request, meeting_id):
    try:
        user_id = request.user_id

        if request.method == "DELETE":
            deleted = services.delete_meeting(
                user_id,
                meeting_id,
            )
            if not deleted:
                response = ResponseHelper().error(
                    "Meeting not found",
                    ErrorCode.notFound,
                )
                return JSONResponse(content=response, status=HttpStatus.notFound.value)

            response = ResponseHelper().success(
                messages.success,
                ErrorCode.success,
                {"deleted": True},
            )
            return JSONResponse(content=response, status=HttpStatus.noContent.value)

        data = body(request)
        meeting, problem = services.update_meeting(
            user_id,
            meeting_id,
            data,
        )

        if problem:
            code = ErrorCode.notFound if problem == "Meeting not found" else ErrorCode.badRequest
            response = ResponseHelper().error(
                problem,
                code,
            )
            return JSONResponse(content=response, status=HttpStatus.notFound.value if code == ErrorCode.notFound else HttpStatus.badRequest.value)

        response = ResponseHelper().success(
            messages.success,
            ErrorCode.success,
            {"meeting": meeting},
        )
        return JSONResponse(content=response)

    except Exception as error:
        response = ResponseHelper().error(
            str(error) or messages.internalServerError,
            getattr(error, "code", ErrorCode.internalServerError),
            str(error),
        )
        return JSONResponse(content=response)


"""HTTP layer for detected meeting suggestions."""

from rest_framework.decorators import api_view
from api.controllers.authentication.jwt import jwt_required
from api.http import query_str
from utils.common import ResponseHelper, JSONResponse, ErrorCode, HttpStatus, messages
from . import services


# List Emails with Detected Meetings
@api_view(["GET"])
@jwt_required
def emails_with_meetings(request):
    try:
        mailbox_id = query_str(request, "mailbox_id")
        meeting_status = query_str(request, "status")

        result = services.list_emails_with_meetings(
            request.user_id,
            mailbox_id,
            meeting_status,
        )
        response = ResponseHelper().success(
            messages.success,
            ErrorCode.success,
            result,
        )
        return JSONResponse(content=response)
    except Exception as error:
        response = ResponseHelper().error(
            str(error) or messages.internalServerError,
            getattr(error, "code", ErrorCode.internalServerError),
            str(error),
        )
        return JSONResponse(content=response)


# Add Detected Meeting to Calendar
@api_view(["POST"])
@jwt_required
def add_meeting(request, email_id):
    try:
        result = services.add_to_calendar(
            request.user_id,
            email_id,
        )

        if not result:
            response = ResponseHelper().error(
                "No detected meeting on this email",
                ErrorCode.notFound,
            )
            return JSONResponse(content=response, status=HttpStatus.notFound.value)

        response = ResponseHelper().success(
            messages.success,
            ErrorCode.success,
            result,
        )
        return JSONResponse(content=response, status=HttpStatus.created.value)

    except Exception as error:
        response = ResponseHelper().error(
            str(error) or messages.internalServerError,
            getattr(error, "code", ErrorCode.internalServerError),
            str(error),
        )
        return JSONResponse(content=response)


# Dismiss Detected Meeting
@api_view(["POST"])
@jwt_required
def dismiss_meeting(request, email_id):
    try:
        email = services.dismiss(
            request.user_id,
            email_id,
        )

        if not email:
            response = ResponseHelper().error(
                "Email not found",
                ErrorCode.notFound,
            )
            return JSONResponse(content=response, status=HttpStatus.notFound.value)

        response = ResponseHelper().success(
            messages.success,
            ErrorCode.success,
            email,
        )
        return JSONResponse(content=response)

    except Exception as error:
        response = ResponseHelper().error(
            str(error) or messages.internalServerError,
            getattr(error, "code", ErrorCode.internalServerError),
            str(error),
        )
        return JSONResponse(content=response)
