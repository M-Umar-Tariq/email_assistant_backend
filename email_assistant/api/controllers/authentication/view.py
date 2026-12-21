"""HTTP layer for user authentication and account management."""

from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from rest_framework import serializers
from rest_framework.decorators import api_view

from api.controllers.authentication.jwt import (
    issue_tokens,
    jwt_required,
    revoke_refresh_token,
    rotate_refresh_token,
)
from api.controllers.administration.services import delete_user
from api.http import body, validate
from utils.common import ResponseHelper, JSONResponse, ErrorCode, HttpStatus, messages, build_error
from . import services


class RegisterSerializer(serializers.Serializer):
    email = serializers.EmailField()
    password = serializers.CharField(min_length=8, write_only=True)
    name = serializers.CharField(max_length=150, required=False, allow_blank=True, default="")
    first_name = serializers.CharField(max_length=75, required=False, allow_blank=True, default="")
    last_name = serializers.CharField(max_length=75, required=False, allow_blank=True, default="")

    def validate(self, attrs):
        first_name = attrs.get("first_name", "").strip()
        last_name = attrs.get("last_name", "").strip()
        name = attrs.get("name", "").strip()

        if not name and (first_name or last_name):
            attrs["name"] = f"{first_name} {last_name}".strip()
        elif not name and not first_name:
            raise serializers.ValidationError({"name": "This field may not be blank."})
        return attrs


class ForgotPasswordSerializer(serializers.Serializer):
    email = serializers.EmailField()


class ResetPasswordSerializer(serializers.Serializer):
    email = serializers.EmailField()
    code = serializers.RegexField(regex=r"^\d{6}$", min_length=6, max_length=6)
    new_password = serializers.CharField(min_length=8, write_only=True)


class LoginSerializer(serializers.Serializer):
    email = serializers.EmailField()
    password = serializers.CharField(write_only=True)


class ProfileUpdateSerializer(serializers.Serializer):
    name = serializers.CharField(max_length=150, required=False)
    timezone = serializers.CharField(max_length=64, required=False)

    def validate_timezone(self, value):
        tz_name = (value or "").strip()
        if not tz_name:
            return "UTC"
        try:
            ZoneInfo(tz_name)
        except (ZoneInfoNotFoundError, ValueError):
            raise serializers.ValidationError(f"Unknown timezone: {tz_name}")
        return tz_name


# Register a New User
@api_view(["POST"])
def register(request):
    try:
        data = validate(RegisterSerializer, request.data)
        user = services.create_user(**data)
        tokens = issue_tokens(user["id"])
        result = {
            "user": user,
            **tokens,
        }
        response = ResponseHelper().success(
            messages.registerSuccess,
            ErrorCode.success,
            result,
        )
        return JSONResponse(content=response, status=HttpStatus.created.value)

    except services.EmailAlreadyExists as exc:
        response = ResponseHelper().error(
            str(exc),
            ErrorCode.conflict,
            str(exc),
        )
        return JSONResponse(content=response, status=HttpStatus.conflict.value)
    except Exception as error:
        response = ResponseHelper().error(
            str(error) or messages.internalServerError,
            getattr(error, "code", ErrorCode.badRequest),
            str(error),
        )
        return JSONResponse(content=response, status=HttpStatus.badRequest.value)


# Send password-reset verification code
@api_view(["POST"])
def forgot_password(request):
    try:
        data = validate(ForgotPasswordSerializer, request.data)
        result = services.request_password_reset(data["email"])
        response = ResponseHelper().success(
            messages.success,
            ErrorCode.success,
            result,
        )
        return JSONResponse(content=response)

    except services.AuthError as exc:
        response = ResponseHelper().error(
            str(exc),
            ErrorCode.notFound,
            str(exc),
        )
        return JSONResponse(content=response, status=HttpStatus.notFound.value)
    except services.EmailDeliveryFailed as exc:
        response = ResponseHelper().error(
            str(exc),
            ErrorCode.badRequest,
            str(exc),
        )
        return JSONResponse(content=response, status=HttpStatus.badRequest.value)
    except Exception as error:
        response = ResponseHelper().error(
            str(error) or messages.internalServerError,
            getattr(error, "code", ErrorCode.badRequest),
            str(error),
        )
        return JSONResponse(content=response, status=HttpStatus.badRequest.value)


# Reset password with email verification code
@api_view(["POST"])
def reset_password(request):
    try:
        data = validate(ResetPasswordSerializer, request.data)
        result = services.reset_password(**data)
        response = ResponseHelper().success(
            messages.success,
            ErrorCode.success,
            result,
        )
        return JSONResponse(content=response)

    except services.InvalidResetCode as exc:
        response = ResponseHelper().error(
            str(exc),
            ErrorCode.badRequest,
            str(exc),
        )
        return JSONResponse(content=response, status=HttpStatus.badRequest.value)
    except services.AuthError as exc:
        response = ResponseHelper().error(
            str(exc),
            ErrorCode.notFound,
            str(exc),
        )
        return JSONResponse(content=response, status=HttpStatus.notFound.value)
    except Exception as error:
        response = ResponseHelper().error(
            str(error) or messages.internalServerError,
            getattr(error, "code", ErrorCode.badRequest),
            str(error),
        )
        return JSONResponse(content=response, status=HttpStatus.badRequest.value)


# Login User
@api_view(["POST"])
def login(request):
    try:
        data = validate(LoginSerializer, request.data)
        user = services.authenticate(**data)
        tokens = issue_tokens(user["id"])
        result = {
            "user": user,
            **tokens,
        }
        response = ResponseHelper().success(
            messages.loginSuccess,
            ErrorCode.success,
            result,
        )
        return JSONResponse(content=response)

    except services.AuthError as exc:
        response = ResponseHelper().error(
            str(exc),
            ErrorCode.unauthorized,
            str(exc),
        )
        return JSONResponse(content=response, status=HttpStatus.unauthorized.value)
    except Exception as error:
        response = ResponseHelper().error(
            str(error) or messages.internalServerError,
            getattr(error, "code", ErrorCode.badRequest),
            str(error),
        )
        return JSONResponse(content=response, status=HttpStatus.badRequest.value)


# Refresh JWT Tokens
@api_view(["POST"])
def refresh(request):
    try:
        data = body(request)
        token = (data.get("refresh_token") or "").strip()

        if not token:
            response = ResponseHelper().error(
                "refresh_token required",
                ErrorCode.badRequest,
            )
            return JSONResponse(content=response, status=HttpStatus.badRequest.value)

        user_id = rotate_refresh_token(token)

        if not user_id or not services.get_user(user_id):
            response = ResponseHelper().error(
                "Invalid or expired refresh token",
                ErrorCode.unauthorized,
            )
            return JSONResponse(content=response, status=HttpStatus.unauthorized.value)

        tokens = issue_tokens(user_id)
        response = ResponseHelper().success(
            messages.refreshSuccess,
            ErrorCode.success,
            tokens,
        )
        return JSONResponse(content=response)

    except Exception as error:
        response = ResponseHelper().error(
            str(error) or messages.internalServerError,
            getattr(error, "code", ErrorCode.unauthorized),
            str(error),
        )
        return JSONResponse(content=response, status=HttpStatus.unauthorized.value)


# Logout User
@api_view(["POST"])
@jwt_required
def logout(request):
    try:
        data = body(request)
        token = (data.get("refresh_token") or "").strip()

        if token:
            revoke_refresh_token(token)

        response = ResponseHelper().success(
            "Logged out",
            ErrorCode.success,
            {"message": "Logged out"},
        )
        return JSONResponse(content=response)

    except Exception as error:
        response = ResponseHelper().error(
            str(error) or messages.internalServerError,
            getattr(error, "code", ErrorCode.internalServerError),
            str(error),
        )
        return JSONResponse(content=response)


# Get or Update Current User
@api_view(["GET", "PATCH"])
@jwt_required
def me(request):
    try:
        user_id = request.user_id

        if request.method == "PATCH":
            data = validate(ProfileUpdateSerializer, request.data)
            updated_user = services.update_user(user_id, data)
            response = ResponseHelper().success(
                messages.success,
                ErrorCode.success,
                updated_user,
            )
            return JSONResponse(content=response)

        user = services.get_user(user_id)
        response = ResponseHelper().success(
            messages.success,
            ErrorCode.success,
            user,
        )
        return JSONResponse(content=response)

    except Exception as error:
        response = ResponseHelper().error(
            str(error) or messages.internalServerError,
            getattr(error, "code", ErrorCode.badRequest),
            str(error),
        )
        return JSONResponse(content=response, status=HttpStatus.badRequest.value)


# Delete Current User Account
@api_view(["POST"])
@jwt_required
def delete_account(request):
    try:
        user_id = request.user_id
        deleted = delete_user(user_id)

        if not deleted:
            response = ResponseHelper().error(
                "Account could not be deleted",
                ErrorCode.badRequest,
            )
            return JSONResponse(content=response, status=HttpStatus.badRequest.value)

        response = ResponseHelper().success(
            messages.success,
            ErrorCode.success,
            {"deleted": True},
        )
        return JSONResponse(content=response, status=HttpStatus.noContent.value)

    except Exception as error:
        response = ResponseHelper().error(
            str(error) or messages.internalServerError,
            getattr(error, "code", ErrorCode.internalServerError),
            str(error),
        )
        return JSONResponse(content=response)
