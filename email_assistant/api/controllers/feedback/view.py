"""HTTP layer for submitting user feedback."""

from rest_framework.decorators import api_view
from api.controllers.authentication.jwt import jwt_required
from api.http import body
from utils.common import ResponseHelper, JSONResponse, ErrorCode, HttpStatus, messages
from . import services


# Submit User Feedback
@api_view(["POST"])
@jwt_required
def feedback_submit(request):
    try:
        data = body(request)
        message = data.get("message", "")
        category = data.get("category")

        result = services.submit_feedback(
            request.user_id,
            message,
            category,
        )

        if not result:
            response = ResponseHelper().error(
                f"Message is required (max {services.MAX_LENGTH} characters).",
                ErrorCode.badRequest,
            )
            return JSONResponse(content=response)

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
