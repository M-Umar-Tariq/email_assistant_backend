"""Small request/response helpers shared by all views."""

from rest_framework import status
from rest_framework.exceptions import ValidationError
from rest_framework.response import Response


def error_response(message: str, http_status: int = status.HTTP_400_BAD_REQUEST, **extra) -> Response:
    return Response({"error": message, **extra}, status=http_status)


def validate(serializer_class, data) -> dict:
    """Validate request data; invalid input raises ValidationError (rendered as 400)."""
    serializer = serializer_class(data=data)
    serializer.is_valid(raise_exception=True)
    return serializer.validated_data


def body(request) -> dict:
    return request.data if isinstance(request.data, dict) else {}


def query_str(request, name: str) -> str | None:
    value = (request.query_params.get(name) or "").strip()
    if not value or value.lower() == "all":
        return None
    return value


def query_int(request, name: str, default: int, minimum: int = 0, maximum: int = 10_000) -> int:
    try:
        value = int(request.query_params.get(name, default))
    except (TypeError, ValueError):
        raise ValidationError({name: "Must be an integer."})
    return max(minimum, min(maximum, value))


def query_bool(request, name: str) -> bool | None:
    value = (request.query_params.get(name) or "").strip().lower()
    if value in ("true", "1", "yes"):
        return True
    if value in ("false", "0", "no"):
        return False
    return None
