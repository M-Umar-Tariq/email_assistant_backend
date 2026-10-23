from urllib.parse import urlencode

from django.conf import settings
from django.http import HttpResponseRedirect
from rest_framework import serializers, status
from rest_framework.decorators import api_view
from rest_framework.response import Response

from api.authentication import jwt_required
from api.http import body, error_response, validate

from api.mail import google_oauth, sync
from api.mail.imap import MailboxConnectionError
from . import services


# ── Request validation ───────────────────────────────────────────────────────

INITIAL_SYNC_MODES = ("only_new", "last_n", "all")


class MailboxCreateSerializer(serializers.Serializer):
    name = serializers.CharField(max_length=100)
    email = serializers.EmailField()
    color = serializers.CharField(max_length=20, default="#0ea5e9")
    imap_host = serializers.CharField()
    imap_port = serializers.IntegerField(default=993, min_value=1, max_value=65535)
    imap_secure = serializers.BooleanField(default=True)
    smtp_host = serializers.CharField()
    smtp_port = serializers.IntegerField(default=587, min_value=1, max_value=65535)
    smtp_secure = serializers.BooleanField(default=True)
    username = serializers.CharField()
    password = serializers.CharField(write_only=True)


class MailboxUpdateSerializer(serializers.Serializer):
    name = serializers.CharField(max_length=100, required=False)
    color = serializers.CharField(max_length=20, required=False)


class SyncRequestSerializer(serializers.Serializer):
    initial_sync = serializers.ChoiceField(choices=INITIAL_SYNC_MODES, required=False, allow_null=True)
    limit = serializers.IntegerField(required=False, allow_null=True, min_value=1, max_value=100_000)

    def validate(self, attrs):
        if attrs.get("initial_sync") == "last_n" and not attrs.get("limit"):
            raise serializers.ValidationError("limit is required when initial_sync is 'last_n'.")
        return attrs


# ── Endpoints ────────────────────────────────────────────────────────────────


@api_view(["GET", "POST"])
@jwt_required
def mailbox_list_create(request):
    if request.method == "GET":
        return Response(services.list_mailboxes(request.user_id))
    data = validate(MailboxCreateSerializer, request.data)
    try:
        mailbox = services.create_mailbox(request.user_id, data)
    except (services.MailboxError, MailboxConnectionError) as exc:
        return error_response(str(exc))
    return Response(mailbox, status=status.HTTP_201_CREATED)


@api_view(["GET", "PATCH", "DELETE"])
@jwt_required
def mailbox_detail(request, mailbox_id):
    if request.method == "GET":
        mailbox = services.get_mailbox(request.user_id, mailbox_id)
    elif request.method == "PATCH":
        mailbox = services.update_mailbox(request.user_id, mailbox_id, validate(MailboxUpdateSerializer, request.data))
    else:
        if not services.delete_mailbox(request.user_id, mailbox_id):
            return error_response("Not found", status.HTTP_404_NOT_FOUND)
        return Response(status=status.HTTP_204_NO_CONTENT)
    if not mailbox:
        return error_response("Not found", status.HTTP_404_NOT_FOUND)
    return Response(mailbox)


@api_view(["POST"])
@jwt_required
def mailbox_sync(request, mailbox_id):
    """Synchronise INBOX now. Body (first sync only): {"initial_sync": "only_new"|"last_n"|"all", "limit": n}."""
    options = validate(SyncRequestSerializer, body(request))
    try:
        result = sync.sync_mailbox(request.user_id, mailbox_id, options.get("initial_sync"), options.get("limit"))
    except LookupError:
        return error_response("Mailbox not found", status.HTTP_404_NOT_FOUND)
    except sync.SyncError as exc:
        return error_response(str(exc), status.HTTP_502_BAD_GATEWAY)
    return Response(result)


@api_view(["POST"])
@jwt_required
def mailbox_stop_sync(request, mailbox_id):
    if not services.find_mailbox(request.user_id, mailbox_id):
        return error_response("Not found", status.HTTP_404_NOT_FOUND)
    return Response({"stopped": sync.stop_sync(request.user_id, mailbox_id)})


@api_view(["GET"])
@jwt_required
def mailbox_google_start(request):
    try:
        return Response({"auth_url": google_oauth.build_auth_url(request.user_id)})
    except ValueError as exc:
        return error_response(str(exc))


@api_view(["GET"])
def mailbox_google_callback(request):
    """Google redirects the browser here; we redirect back to the web app with the outcome."""
    app_url = settings.FRONTEND_APP_URL.rstrip("/")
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
