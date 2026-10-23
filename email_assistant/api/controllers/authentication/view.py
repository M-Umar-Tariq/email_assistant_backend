from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from rest_framework import serializers, status
from rest_framework.decorators import api_view
from rest_framework.response import Response

from api.authentication import issue_tokens, jwt_required, revoke_refresh_token, rotate_refresh_token
from api.controllers.administration.services import delete_user
from api.http import body, error_response, validate
from . import services


# ── Request validation ───────────────────────────────────────────────────────

class RegisterSerializer(serializers.Serializer):
    email = serializers.EmailField()
    password = serializers.CharField(min_length=8, write_only=True)
    name = serializers.CharField(max_length=150)


class LoginSerializer(serializers.Serializer):
    email = serializers.EmailField()
    password = serializers.CharField(write_only=True)


class ProfileUpdateSerializer(serializers.Serializer):
    name = serializers.CharField(max_length=150, required=False)
    timezone = serializers.CharField(max_length=64, required=False)

    def validate_timezone(self, value):
        try:
            ZoneInfo(value)
        except (ZoneInfoNotFoundError, ValueError):
            raise serializers.ValidationError("Unknown timezone.")
        return value


# ── Endpoints ────────────────────────────────────────────────────────────────


@api_view(["POST"])
def register(request):
    data = validate(RegisterSerializer, request.data)
    try:
        user = services.create_user(**data)
    except services.AuthError as exc:
        return error_response(str(exc), status.HTTP_409_CONFLICT)
    return Response({"user": user, **issue_tokens(user["id"])}, status=status.HTTP_201_CREATED)


@api_view(["POST"])
def login(request):
    data = validate(LoginSerializer, request.data)
    try:
        user = services.authenticate(**data)
    except services.AuthError as exc:
        return error_response(str(exc), status.HTTP_401_UNAUTHORIZED)
    return Response({"user": user, **issue_tokens(user["id"])})


@api_view(["POST"])
def refresh(request):
    token = (body(request).get("refresh_token") or "").strip()
    if not token:
        return error_response("refresh_token required")
    user_id = rotate_refresh_token(token)
    if not user_id or not services.get_user(user_id):
        return error_response("Invalid or expired refresh token", status.HTTP_401_UNAUTHORIZED)
    return Response(issue_tokens(user_id))


@api_view(["POST"])
@jwt_required
def logout(request):
    token = (body(request).get("refresh_token") or "").strip()
    if token:
        revoke_refresh_token(token)
    return Response({"message": "Logged out"})


@api_view(["GET", "PATCH"])
@jwt_required
def me(request):
    if request.method == "PATCH":
        return Response(services.update_user(request.user_id, validate(ProfileUpdateSerializer, request.data)))
    return Response(services.get_user(request.user_id))


@api_view(["POST"])
@jwt_required
def delete_account(request):
    """Permanently delete the authenticated user and all of their data."""
    if not delete_user(request.user_id):
        return error_response("Account could not be deleted")
    return Response(status=status.HTTP_204_NO_CONTENT)
