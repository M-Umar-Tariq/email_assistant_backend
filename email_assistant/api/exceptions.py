"""DRF exception handler: every error response is JSON with an `error` message."""

import logging

from rest_framework import status
from rest_framework.response import Response
from rest_framework.views import exception_handler as drf_exception_handler

logger = logging.getLogger(__name__)


# Keys that carry the message itself rather than the name of a field.
_UNNAMED = ("detail", "non_field_errors")


def _first_message(detail) -> str:
    """One readable sentence, naming the field at fault when there is one."""
    if isinstance(detail, dict):
        for field, value in detail.items():
            message = _first_message(value)
            return message if field in _UNNAMED else f"{field}: {message}"
        return "Invalid request"
    if isinstance(detail, list):
        return _first_message(detail[0]) if detail else "Invalid request"
    return str(detail)


def exception_handler(exc, context):
    response = drf_exception_handler(exc, context)
    if response is not None:
        details = response.data
        response.data = {"error": _first_message(details)}
        if isinstance(details, dict) and "detail" not in details:
            response.data["details"] = details
        return response

    logger.exception("Unhandled error in %s", context.get("view"))
    return Response({"error": "Internal server error"}, status=status.HTTP_500_INTERNAL_SERVER_ERROR)
