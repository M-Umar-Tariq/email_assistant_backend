from rest_framework.decorators import api_view
from api.controllers.authentication.jwt import admin_required
from api.http import body, query_int, query_str
from utils.common import ResponseHelper, JSONResponse, ErrorCode, messages
from . import services
from .services import (
    DEFAULT_ACTIVITY_EVENTS,
    DEFAULT_PAGE_SIZE,
    MAX_ACTIVITY_EVENTS,
    MAX_PAGE_SIZE,
)


def _paging(request) -> tuple[int, int]:
    page = query_int(request, "page", 1, minimum=1)
    limit = query_int(
        request,
        "limit",
        DEFAULT_PAGE_SIZE,
        minimum=1,
        maximum=MAX_PAGE_SIZE,
    )
    return page, limit


# Dashboard Statistics
@api_view(["GET"])
@admin_required
def stats(request):
    try:
        result = services.get_stats()
        if result is not None:
            response = ResponseHelper().success(
                messages.adminStatsSuccess,
                ErrorCode.success,
                result,
            )
            return JSONResponse(content=response)
        else:
            response = ResponseHelper().error(
                messages.failed,
                ErrorCode.badRequest,
            )
            return JSONResponse(content=response)
    except Exception as error:
        response = ResponseHelper().error(
            str(error) or messages.internalServerError,
            getattr(error, "code", ErrorCode.internalServerError),
            error,
        )
        return JSONResponse(content=response)


# Recent Activity
@api_view(["GET"])
@admin_required
def recent_activity(request):
    try:
        limit = query_int(
            request,
            "limit",
            DEFAULT_ACTIVITY_EVENTS,
            minimum=1,
            maximum=MAX_ACTIVITY_EVENTS,
        )
        result = services.get_recent_activity(limit)
        if result is not None:
            response = ResponseHelper().success(
                messages.adminActivitySuccess,
                ErrorCode.success,
                result,
            )
            return JSONResponse(content=response)
        else:
            response = ResponseHelper().error(
                messages.failed,
                ErrorCode.badRequest,
            )
            return JSONResponse(content=response)
    except Exception as error:
        response = ResponseHelper().error(
            str(error) or messages.internalServerError,
            getattr(error, "code", ErrorCode.internalServerError),
            error,
        )
        return JSONResponse(content=response)


# Feedback List
@api_view(["GET"])
@admin_required
def feedback_list(request):
    try:
        search = query_str(request, "q")
        category = query_str(request, "category")
        page, limit = _paging(request)

        result = services.list_feedback(search, category, page, limit)
        if result is not None:
            response = ResponseHelper().success(
                messages.adminFeedbackSuccess,
                ErrorCode.success,
                result,
            )
            return JSONResponse(content=response)
        else:
            response = ResponseHelper().error(
                messages.failed,
                ErrorCode.badRequest,
            )
            return JSONResponse(content=response)
    except Exception as error:
        response = ResponseHelper().error(
            str(error) or messages.internalServerError,
            getattr(error, "code", ErrorCode.internalServerError),
            error,
        )
        return JSONResponse(content=response)


# Mailboxes List
@api_view(["GET"])
@admin_required
def mailboxes_list(request):
    try:
        search = query_str(request, "q")
        sync_status = query_str(request, "sync_status")
        page, limit = _paging(request)

        result = services.list_all_mailboxes(search, sync_status, page, limit)
        if result is not None:
            response = ResponseHelper().success(
                messages.mailboxListSuccess,
                ErrorCode.success,
                result,
            )
            return JSONResponse(content=response)
        else:
            response = ResponseHelper().error(
                messages.failed,
                ErrorCode.badRequest,
            )
            return JSONResponse(content=response)
    except Exception as error:
        response = ResponseHelper().error(
            str(error) or messages.internalServerError,
            getattr(error, "code", ErrorCode.internalServerError),
            error,
        )
        return JSONResponse(content=response)


# Users List
@api_view(["GET"])
@admin_required
def users_list(request):
    try:
        search = query_str(request, "q")
        page, limit = _paging(request)

        result = services.list_users(search, page, limit)
        if result is not None:
            response = ResponseHelper().success(
                messages.adminUsersSuccess,
                ErrorCode.success,
                result,
            )
            return JSONResponse(content=response)
        else:
            response = ResponseHelper().error(
                messages.failed,
                ErrorCode.badRequest,
            )
            return JSONResponse(content=response)
    except Exception as error:
        response = ResponseHelper().error(
            str(error) or messages.internalServerError,
            getattr(error, "code", ErrorCode.internalServerError),
            error,
        )
        return JSONResponse(content=response)


# User Details, Update, and Delete
@api_view(["GET", "PATCH", "DELETE"])
@admin_required
def user_detail(request, user_id: str):
    try:
        if request.method == "GET":
            result = services.get_user_detail(user_id)
            if not result:
                response = ResponseHelper().error(
                    messages.notFound,
                    ErrorCode.notFound,
                )
                return JSONResponse(content=response)
            response = ResponseHelper().success(
                messages.success,
                ErrorCode.success,
                result,
            )
            return JSONResponse(content=response)

        elif request.method == "DELETE":
            result = services.delete_user_service(request.user_id, user_id)
            response = ResponseHelper().success(
                messages.success,
                ErrorCode.success,
                result,
            )
            return JSONResponse(content=response)

        elif request.method == "PATCH":
            data = body(request)
            result = services.update_user_service(request.user_id, user_id, data)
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
            error,
        )
        return JSONResponse(content=response)
