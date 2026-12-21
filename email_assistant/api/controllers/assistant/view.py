"""HTTP layer for the conversational assistant."""

from django.http import StreamingHttpResponse
from rest_framework.decorators import api_view

from api.controllers.authentication.jwt import jwt_required
from api.http import body
from utils.common import ResponseHelper, JSONResponse, ErrorCode, HttpStatus, messages, build_error
from . import services


def _answer(request):
    data = body(request)
    message = str(data.get("query") or data.get("message") or "").strip()

    if not message:
        raise build_error("query is required", ErrorCode.badRequest)

    history = data.get("history")
    if not isinstance(history, list):
        history = []

    mailbox_id = data.get("mailbox_id") or None
    user_timezone = data.get("timezone")

    result = services.ask(
        request.user_id,
        message,
        mailbox_id,
        history,
        user_timezone,
    )
    return result


def _stream_response(request):
    data = body(request)
    message = str(data.get("query") or data.get("message") or "").strip()

    if not message:
        response = ResponseHelper().error("query is required", ErrorCode.badRequest)
        return JSONResponse(content=response, status=HttpStatus.badRequest.value)

    history = data.get("history")
    if not isinstance(history, list):
        history = []

    mailbox_id = data.get("mailbox_id") or None
    user_timezone = data.get("timezone")

    stream_generator = services.stream_ask(
        request.user_id,
        message,
        mailbox_id,
        history,
        user_timezone,
    )

    response = StreamingHttpResponse(
        stream_generator,
        content_type="text/event-stream",
    )
    response["Cache-Control"] = "no-cache"
    response["X-Accel-Buffering"] = "no"
    return response


# Ask Assistant (Supports Regular JSON & SSE Streaming)
@api_view(["POST"])
@jwt_required
def ask(request):
    try:
        data = body(request)
        wants_stream = (
            request.GET.get("stream") == "true"
            or (isinstance(data, dict) and data.get("stream") is True)
            or request.headers.get("Accept") == "text/event-stream"
        )

        if wants_stream:
            return _stream_response(request)

        result = _answer(request)
        response = ResponseHelper().success(
            messages.assistantAskSuccess,
            ErrorCode.success,
            result,
        )
        return JSONResponse(content=response)

    except Exception as error:
        response = ResponseHelper().error(
            str(error) or messages.internalServerError,
            getattr(error, "code", ErrorCode.badRequest),
            str(error),
        )
        return JSONResponse(content=response, status=HttpStatus.badRequest.value)


# Dedicated SSE Stream Route
@api_view(["POST"])
@jwt_required
def ask_stream(request):
    return _stream_response(request)


# Chat Assistant (Mobile App)
@api_view(["POST"])
@jwt_required
def chat(request):
    try:
        data = body(request)
        wants_stream = (
            request.GET.get("stream") == "true"
            or (isinstance(data, dict) and data.get("stream") is True)
            or request.headers.get("Accept") == "text/event-stream"
        )

        if wants_stream:
            return _stream_response(request)

        result = _answer(request)
        response_data = {
            **result,
            "content": result.get("answer", ""),
        }
        response = ResponseHelper().success(
            messages.assistantChatSuccess,
            ErrorCode.success,
            response_data,
        )
        return JSONResponse(content=response)

    except Exception as error:
        response = ResponseHelper().error(
            str(error) or messages.internalServerError,
            getattr(error, "code", ErrorCode.badRequest),
            str(error),
        )
        return JSONResponse(content=response, status=HttpStatus.badRequest.value)


# Email Suggestions
@api_view(["GET"])
@jwt_required
def suggestions(request):
    try:
        mailbox_id = request.query_params.get("mailbox_id")
        result = services.get_assistant_suggestions(request.user_id, mailbox_id)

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


"""HTTP layer for AI-powered email features."""

from rest_framework.decorators import api_view
from api.controllers.authentication.jwt import jwt_required
from api.http import body, query_bool
from utils.common import ResponseHelper, JSONResponse, ErrorCode, HttpStatus, messages, build_error
from . import intelligence

SUGGESTED_QUESTIONS = [
    "Summarize today's emails",
    "What are my open action items?",
    "Who is waiting on my response?",
    "Show me my unread important emails",
    "Which emails have attachments this week?",
    "Draft a reply to my latest email",
]


# Ask a Question About an Email
@api_view(["POST"])
@jwt_required
def ask_about_email(request, email_id):
    try:
        data = body(request)
        query = str(data.get("query") or "").strip()

        if not query:
            raise build_error("query is required", ErrorCode.badRequest)

        result = intelligence.ask_about_email(
            request.user_id,
            email_id,
            query,
        )

        if not result:
            response = ResponseHelper().error(
                "Email not found",
                ErrorCode.notFound,
            )
            return JSONResponse(content=response, status=HttpStatus.notFound.value)

        response = ResponseHelper().success(
            messages.assistantAskSuccess,
            ErrorCode.success,
            result,
        )
        return JSONResponse(content=response)

    except Exception as error:
        from utils.common import AppError

        if isinstance(error, AppError):
            code = error.code
        else:
            code = ErrorCode.badRequest
        response = ResponseHelper().error(
            str(error) or messages.internalServerError,
            code,
            str(error),
        )
        status = (
            HttpStatus.notFound.value
            if code == ErrorCode.notFound
            else HttpStatus.badRequest.value
        )
        return JSONResponse(content=response, status=status)


# Generate Instant Email Replies
@api_view(["GET"])
@jwt_required
def instant_replies(request, email_id):
    try:
        replies = intelligence.instant_replies(
            request.user_id,
            email_id,
        )

        if replies is None:
            response = ResponseHelper().error(
                "Email not found",
                ErrorCode.notFound,
            )
            return JSONResponse(content=response, status=HttpStatus.notFound.value)

        response = ResponseHelper().success(
            messages.instantRepliesSuccess,
            ErrorCode.success,
            replies,
        )
        return JSONResponse(content=response)

    except Exception as error:
        response = ResponseHelper().error(
            str(error) or messages.internalServerError,
            getattr(error, "code", ErrorCode.internalServerError),
            str(error),
        )
        return JSONResponse(content=response)


# Generate Email Thread Summary
@api_view(["GET"])
@jwt_required
def thread_summary(request, email_id):
    try:
        force = bool(query_bool(request, "force"))
        result = intelligence.thread_summary(
            request.user_id,
            email_id,
            force=force,
        )

        if not result:
            response = ResponseHelper().error(
                "Email not found",
                ErrorCode.notFound,
            )
            return JSONResponse(content=response, status=HttpStatus.notFound.value)

        response = ResponseHelper().success(
            messages.threadSummarySuccess,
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


# Get Suggested Questions
@api_view(["GET"])
@jwt_required
def suggested_questions(request):
    try:
        response = ResponseHelper().success(
            messages.success,
            ErrorCode.success,
            SUGGESTED_QUESTIONS,
        )
        return JSONResponse(content=response)
    except Exception as error:
        response = ResponseHelper().error(
            str(error) or messages.internalServerError,
            getattr(error, "code", ErrorCode.internalServerError),
            str(error),
        )
        return JSONResponse(content=response)


# Get Follow-Ups ("Needs Reply" Tracker)
@api_view(["GET"])
@jwt_required
def follow_ups(request):
    try:
        try:
            days = int(request.GET.get("days", 3))
        except (ValueError, TypeError):
            days = 3

        try:
            limit = int(request.GET.get("limit", 20))
        except (ValueError, TypeError):
            limit = 20

        items = intelligence.get_follow_ups(
            request.user_id,
            days=days,
            limit=limit,
        )

        result = {
            "follow_ups": items,
            "count": len(items),
        }
        response = ResponseHelper().success(
            messages.followUpsSuccess,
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


"""HTTP layer for carrying out actions the user approved."""

from rest_framework.decorators import api_view
from api.controllers.authentication.jwt import jwt_required
from api.http import body
from utils.common import ResponseHelper, JSONResponse, ErrorCode, messages, build_error
from . import actions


# Execute an Approved Action
@api_view(["POST"])
@jwt_required
def execute(request):
    try:
        action = body(request)

        if not action.get("type"):
            raise build_error("action data with 'type' is required", ErrorCode.badRequest)

        result = actions.execute_action(
            request.user_id,
            action,
        )

        response = ResponseHelper().success(
            messages.emailActionSuccess,
            ErrorCode.success,
            result,
        )
        return JSONResponse(content=response)
    except Exception as error:
        response = ResponseHelper().error(
            str(error) or messages.internalServerError,
            getattr(error, "code", ErrorCode.badRequest),
            str(error),
        )
        return JSONResponse(content=response)


# Reject an Action
@api_view(["POST"])
@jwt_required
def reject(request, action_id):
    try:
        result = {
            "id": action_id,
            "status": "rejected",
        }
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


"""HTTP layer for user profiles learned from emails."""

from rest_framework.decorators import api_view
from api.controllers.authentication.jwt import jwt_required
from api.http import body, query_str
from utils.common import ResponseHelper, JSONResponse, ErrorCode, messages
from . import profile as profile_services


# Get User Profile
@api_view(["GET"])
@jwt_required
def profile(request):
    try:
        mailbox_id = query_str(request, "mailbox_id")
        result = profile_services.get_profile(request.user_id, mailbox_id)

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


# Build or Rebuild User Profile
@api_view(["POST"])
@jwt_required
def build_profile(request):
    try:
        data = body(request)
        mailbox_id = str(data.get("mailbox_id") or "").strip() or None

        result = profile_services.get_profile(
            request.user_id,
            mailbox_id,
            force_rebuild=True,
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
