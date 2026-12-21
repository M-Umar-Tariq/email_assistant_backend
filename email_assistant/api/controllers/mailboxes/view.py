"""HTTP layer for mailbox management, synchronization, and Google OAuth."""

from urllib.parse import urlencode

from django.conf import settings
from django.http import HttpResponseRedirect
from rest_framework import serializers
from rest_framework.decorators import api_view

from api.controllers.authentication.jwt import jwt_required
from api.http import body, validate
from api.controllers.mailboxes import google_oauth, sync
from api.controllers.mailboxes.imap import MailboxConnectionError
from utils.common import ResponseHelper, JSONResponse, ErrorCode, HttpStatus, messages, build_error
from . import services

INITIAL_SYNC_MODES = (
    "only_new",
    "last_n",
    "all",
)


class MailboxCreateSerializer(serializers.Serializer):
    name = serializers.CharField(max_length=100)
    email = serializers.EmailField()
    color = serializers.CharField(max_length=20, default="#0ea5e9")
    imap_host = serializers.CharField()
    imap_port = serializers.IntegerField(default=993, min_value=1, max_value=65535)
    imap_secure = serializers.BooleanField(default=True)
    smtp_host = serializers.CharField()
    smtp_port = serializers.IntegerField(default=587, min_value=1, max_value=65535)
    smtp_secure = serializers.BooleanField(default=False)
    username = serializers.CharField(max_length=255)
    password = serializers.CharField(write_only=True)
    initial_sync = serializers.ChoiceField(choices=INITIAL_SYNC_MODES, default="only_new")
    initial_sync_limit = serializers.IntegerField(default=50, min_value=1, max_value=5000)


class MailboxUpdateSerializer(serializers.Serializer):
    name = serializers.CharField(max_length=100, required=False)
    color = serializers.CharField(max_length=20, required=False)
    smtp_host = serializers.CharField(required=False)
    smtp_port = serializers.IntegerField(min_value=1, max_value=65535, required=False)
    smtp_secure = serializers.BooleanField(required=False)
    username = serializers.CharField(max_length=255, required=False)
    password = serializers.CharField(write_only=True, required=False)


class SyncRequestSerializer(serializers.Serializer):
    initial_sync = serializers.ChoiceField(choices=INITIAL_SYNC_MODES, required=False, allow_null=True)
    limit = serializers.IntegerField(min_value=1, max_value=100_000, required=False, allow_null=True)

    def validate(self, attrs):
        if attrs.get("initial_sync") == "last_n" and not attrs.get("limit"):
            raise serializers.ValidationError("limit is required when initial_sync is 'last_n'.")
        return attrs


# List Mailboxes or Create a New One
@api_view(["GET", "POST"])
@jwt_required
def mailbox_list_create(request):
    try:
        user_id = request.user_id

        if request.method == "POST":
            data = validate(MailboxCreateSerializer, body(request))
            result = services.create_mailbox(user_id, data)
            response = ResponseHelper().success(
                messages.mailboxCreateSuccess,
                ErrorCode.success,
                result,
            )
            return JSONResponse(content=response, status=HttpStatus.created.value)

        result = services.list_mailboxes(user_id)
        response = ResponseHelper().success(
            messages.mailboxListSuccess,
            ErrorCode.success,
            result,
        )
        return JSONResponse(content=response)

    except (MailboxConnectionError, services.MailboxError) as exc:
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
        return JSONResponse(content=response)


mailbox_list = mailbox_list_create


# Retrieve, Update, or Delete a Mailbox
@api_view(["GET", "PATCH", "DELETE"])
@jwt_required
def mailbox_detail(request, mailbox_id):
    try:
        user_id = request.user_id

        if request.method == "GET":
            mailbox = services.get_mailbox(user_id, mailbox_id)
            if not mailbox:
                response = ResponseHelper().error(
                    messages.notFound,
                    ErrorCode.notFound,
                )
                return JSONResponse(content=response, status=HttpStatus.notFound.value)
            response = ResponseHelper().success(
                messages.mailboxDetailSuccess,
                ErrorCode.success,
                mailbox,
            )
            return JSONResponse(content=response)

        elif request.method == "PATCH":
            data = validate(MailboxUpdateSerializer, request.data)
            mailbox = services.update_mailbox(user_id, mailbox_id, data)
            if not mailbox:
                response = ResponseHelper().error(
                    messages.notFound,
                    ErrorCode.notFound,
                )
                return JSONResponse(content=response, status=HttpStatus.notFound.value)
            response = ResponseHelper().success(
                messages.mailboxUpdateSuccess,
                ErrorCode.success,
                mailbox,
            )
            return JSONResponse(content=response)

        else:
            deleted = services.delete_mailbox(user_id, mailbox_id)
            if not deleted:
                response = ResponseHelper().error(
                    messages.notFound,
                    ErrorCode.notFound,
                )
                return JSONResponse(content=response, status=HttpStatus.notFound.value)
            response = ResponseHelper().success(
                messages.mailboxDeleteSuccess,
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


# Synchronize Mailbox
@api_view(["POST"])
@jwt_required
def mailbox_sync(request, mailbox_id):
    try:
        user_id = request.user_id
        options = validate(SyncRequestSerializer, body(request))
        initial_sync = options.get("initial_sync")
        limit = options.get("limit")

        result = sync.sync_mailbox(
            user_id,
            mailbox_id,
            initial_sync,
            limit,
        )
        response = ResponseHelper().success(
            messages.success,
            ErrorCode.success,
            result,
        )
        return JSONResponse(content=response)

    except LookupError:
        response = ResponseHelper().error(
            "Mailbox not found",
            ErrorCode.notFound,
        )
        return JSONResponse(content=response, status=HttpStatus.notFound.value)
    except sync.SyncError as exc:
        response = ResponseHelper().error(
            str(exc),
            ErrorCode.badRequest,
            str(exc),
        )
        return JSONResponse(content=response, status=502)
    except Exception as error:
        response = ResponseHelper().error(
            str(error) or messages.internalServerError,
            getattr(error, "code", ErrorCode.internalServerError),
            str(error),
        )
        return JSONResponse(content=response)


# Stop Mailbox Synchronization
@api_view(["POST"])
@jwt_required
def mailbox_stop_sync(request, mailbox_id):
    try:
        user_id = request.user_id
        mailbox = services.find_mailbox(user_id, mailbox_id)
        if not mailbox:
            response = ResponseHelper().error(
                "Not found",
                ErrorCode.notFound,
            )
            return JSONResponse(content=response, status=HttpStatus.notFound.value)

        stopped = sync.stop_sync(user_id, mailbox_id)
        response = ResponseHelper().success(
            messages.success,
            ErrorCode.success,
            {"stopped": stopped},
        )
        return JSONResponse(content=response)

    except Exception as error:
        response = ResponseHelper().error(
            str(error) or messages.internalServerError,
            getattr(error, "code", ErrorCode.internalServerError),
            str(error),
        )
        return JSONResponse(content=response)


# Start Google Mailbox Connection
@api_view(["GET"])
@jwt_required
def mailbox_google_start(request):
    try:
        user_id = request.user_id
        name = (request.GET.get("name") or "").strip()
        color = (request.GET.get("color") or "").strip()

        auth_url = google_oauth.build_auth_url(
            user_id,
            name=name,
            color=color,
        )
        response = ResponseHelper().success(
            messages.success,
            ErrorCode.success,
            {"auth_url": auth_url},
        )
        return JSONResponse(content=response)

    except ValueError as exc:
        response = ResponseHelper().error(
            str(exc),
            ErrorCode.badRequest,
            str(exc),
        )
        return JSONResponse(content=response)
    except Exception as error:
        response = ResponseHelper().error(
            str(error) or messages.internalServerError,
            getattr(error, "code", ErrorCode.internalServerError),
            str(error),
        )
        return JSONResponse(content=response)


# Google OAuth Callback
@api_view(["GET"])
def mailbox_google_callback(request):
    app_url = getattr(settings, "FRONTEND_APP_URL", "http://localhost:3000").rstrip("/")
    code = (request.GET.get("code") or "").strip()
    state = (request.GET.get("state") or "").strip()
    if not code or not state:
        return HttpResponseRedirect(f"{app_url}/app?gmail_connect=error")
    try:
        mailbox = services.connect_google_mailbox(code, state)
    except Exception:
        return HttpResponseRedirect(f"{app_url}/app?gmail_connect=error")
    query = urlencode({"gmail_connect": "success", "mailbox_id": mailbox["id"], "mailbox_name": mailbox["name"]})
    return HttpResponseRedirect(f"{app_url}/app?{query}")
