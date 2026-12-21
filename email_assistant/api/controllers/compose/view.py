"""HTTP layer for email drafting and contact intelligence."""

from django.http import StreamingHttpResponse
from rest_framework.decorators import api_view

from api.controllers.authentication.jwt import jwt_required
from api.http import body
from utils.common import ResponseHelper, JSONResponse, ErrorCode, HttpStatus, messages, build_error
from . import services


def _text(request) -> str:
    data = body(request)
    return str(data.get("text") or "").strip()


# Generate Email Draft
@api_view(["POST"])
@jwt_required
def generate(request):
    try:
        data = body(request)
        recipient = str(data.get("to") or "")
        subject = str(data.get("subject") or "")
        context = str(data.get("context") or "")
        tone = str(data.get("tone") or "formal")
        sender_name = str(data.get("sender_name") or "")

        wants_stream = (
            request.GET.get("stream") == "true"
            or (isinstance(data, dict) and data.get("stream") is True)
            or request.headers.get("Accept") == "text/event-stream"
        )

        if wants_stream:
            stream_generator = services.generate_draft_stream(
                request.user_id,
                to=recipient,
                subject=subject,
                context=context,
                tone=tone,
                sender_name=sender_name,
            )
            response = StreamingHttpResponse(
                stream_generator,
                content_type="text/event-stream",
            )
            response["Cache-Control"] = "no-cache"
            response["X-Accel-Buffering"] = "no"
            return response

        draft = services.generate_draft(
            request.user_id,
            to=recipient,
            subject=subject,
            context=context,
            tone=tone,
            sender_name=sender_name,
        )

        response = ResponseHelper().success(
            messages.composeGenerateSuccess,
            ErrorCode.success,
            {"draft": draft},
        )
        return JSONResponse(content=response)

    except Exception as error:
        response = ResponseHelper().error(
            str(error) or messages.internalServerError,
            getattr(error, "code", ErrorCode.internalServerError),
            str(error),
        )
        return JSONResponse(content=response)


# Explicit SSE Stream Endpoint for Draft Generation
@api_view(["POST"])
@jwt_required
def generate_stream(request):
    data = body(request)
    recipient = str(data.get("to") or "")
    subject = str(data.get("subject") or "")
    context = str(data.get("context") or "")
    tone = str(data.get("tone") or "formal")
    sender_name = str(data.get("sender_name") or "")

    stream_generator = services.generate_draft_stream(
        request.user_id,
        to=recipient,
        subject=subject,
        context=context,
        tone=tone,
        sender_name=sender_name,
    )
    response = StreamingHttpResponse(
        stream_generator,
        content_type="text/event-stream",
    )
    response["Cache-Control"] = "no-cache"
    response["X-Accel-Buffering"] = "no"
    return response


# Rewrite Email Text
@api_view(["POST"])
@jwt_required
def rewrite(request):
    try:
        text = _text(request)
        if not text:
            raise build_error("text is required", ErrorCode.badRequest)

        data = body(request)
        action = str(data.get("action") or "polish")

        wants_stream = (
            request.GET.get("stream") == "true"
            or (isinstance(data, dict) and data.get("stream") is True)
            or request.headers.get("Accept") == "text/event-stream"
        )

        if wants_stream:
            stream_generator = services.rewrite_stream(
                text,
                action,
            )
            response = StreamingHttpResponse(
                stream_generator,
                content_type="text/event-stream",
            )
            response["Cache-Control"] = "no-cache"
            response["X-Accel-Buffering"] = "no"
            return response

        rewritten = services.rewrite(
            text,
            action,
        )

        response = ResponseHelper().success(
            messages.composeRewriteSuccess,
            ErrorCode.success,
            {"rewritten": rewritten},
        )
        return JSONResponse(content=response)

    except Exception as error:
        response = ResponseHelper().error(
            str(error) or messages.internalServerError,
            getattr(error, "code", ErrorCode.badRequest),
            str(error),
        )
        return JSONResponse(content=response)


# Explicit SSE Stream Endpoint for Rewriting
@api_view(["POST"])
@jwt_required
def rewrite_stream(request):
    text = _text(request)
    if not text:
        response = ResponseHelper().error("text is required", ErrorCode.badRequest)
        return JSONResponse(content=response, status=HttpStatus.badRequest.value)

    data = body(request)
    action = str(data.get("action") or "polish")

    stream_generator = services.rewrite_stream(
        text,
        action,
    )
    response = StreamingHttpResponse(
        stream_generator,
        content_type="text/event-stream",
    )
    response["Cache-Control"] = "no-cache"
    response["X-Accel-Buffering"] = "no"
    return response


# Get Contact Intelligence
@api_view(["GET"])
@jwt_required
def contact_intelligence(request):
    try:
        address = (request.query_params.get("email") or "").strip()
        if not address:
            raise build_error("email param is required", ErrorCode.badRequest)

        data = services.contact_intelligence(
            request.user_id,
            address,
        )

        if not data:
            response = ResponseHelper().error(
                "Contact not found",
                ErrorCode.notFound,
            )
            return JSONResponse(content=response, status=HttpStatus.notFound.value)

        response = ResponseHelper().success(
            messages.success,
            ErrorCode.success,
            data,
        )
        return JSONResponse(content=response)

    except Exception as error:
        response = ResponseHelper().error(
            str(error) or messages.internalServerError,
            getattr(error, "code", ErrorCode.internalServerError),
            str(error),
        )
        return JSONResponse(content=response)
