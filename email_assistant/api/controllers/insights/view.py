from rest_framework.decorators import api_view
from api.controllers.authentication.jwt import jwt_required
from api.http import query_int, query_str
from utils.common import ResponseHelper, JSONResponse, ErrorCode, messages
from . import services


def _days(request) -> int:
    return query_int(request, "days", 7, minimum=1, maximum=365)


# Overview Analytics
@api_view(["GET"])
@jwt_required
def overview(request):
    try:
        user_id = request.user_id
        days = _days(request)
        mailbox_id = query_str(request, "mailbox_id")

        result = services.get_overview(user_id, days, mailbox_id)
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


# Email Volume Analytics
@api_view(["GET"])
@jwt_required
def volume(request):
    try:
        user_id = request.user_id
        days = _days(request)
        mailbox_id = query_str(request, "mailbox_id")

        result = services.get_volume(user_id, days, mailbox_id)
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


# Top Email Senders
@api_view(["GET"])
@jwt_required
def top_senders(request):
    try:
        user_id = request.user_id
        limit = query_int(request, "limit", 10, minimum=1, maximum=100)
        mailbox_id = query_str(request, "mailbox_id")

        result = services.get_top_senders(user_id, limit, mailbox_id)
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


# Email Categories Analytics
@api_view(["GET"])
@jwt_required
def categories(request):
    try:
        user_id = request.user_id
        days = _days(request)
        mailbox_id = query_str(request, "mailbox_id")

        result = services.get_categories(user_id, days, mailbox_id)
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


# Email Metrics
@api_view(["GET"])
@jwt_required
def metrics(request):
    try:
        user_id = request.user_id
        days = _days(request)
        mailbox_id = query_str(request, "mailbox_id")

        result = services.get_metrics(user_id, days, mailbox_id)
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


"""HTTP layer for email briefings."""

from rest_framework.decorators import api_view
from api.controllers.authentication.jwt import jwt_required
from api.http import query_str
from utils.common import ResponseHelper, JSONResponse, ErrorCode, messages
from . import services


# Get Email Briefing
@api_view(["GET"])
@jwt_required
def briefing(request):
    try:
        user_id = request.user_id
        mailbox_id = query_str(request, "mailbox_id")

        result = services.get_briefing(
            user_id,
            mailbox_id,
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


# Generate AI Email Briefing
@api_view(["GET"])
@jwt_required
def ai_briefing(request):
    try:
        user_id = request.user_id
        mailbox_id = query_str(request, "mailbox_id")

        briefing_rows = services.generate_ai_briefing(
            user_id,
            mailbox_id,
        )
        result = {"briefing": briefing_rows}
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
