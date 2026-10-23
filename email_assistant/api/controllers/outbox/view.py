"""HTTP layer for sending email."""

from rest_framework import serializers, status
from rest_framework.decorators import api_view
from rest_framework.response import Response

from api.authentication import jwt_required
from api.http import error_response, validate
from . import services

MAX_SUBJECT = 998


# ── Request validation ───────────────────────────────────────────────────────

class SendSerializer(serializers.Serializer):
    mailbox_id = serializers.CharField()
    to = serializers.ListField(child=serializers.EmailField(), min_length=1)
    cc = serializers.ListField(child=serializers.EmailField(), required=False, default=list)
    subject = serializers.CharField(allow_blank=True, max_length=MAX_SUBJECT)
    body = serializers.CharField()


class ReplySerializer(serializers.Serializer):
    mailbox_id = serializers.CharField(required=False, allow_blank=True)
    to = serializers.ListField(child=serializers.EmailField(), required=False, default=list)
    cc = serializers.ListField(child=serializers.EmailField(), required=False, default=list)
    subject = serializers.CharField(required=False, allow_blank=True, max_length=MAX_SUBJECT)
    body = serializers.CharField()


class ForwardSerializer(serializers.Serializer):
    mailbox_id = serializers.CharField(required=False, allow_blank=True)
    to = serializers.ListField(child=serializers.EmailField(), min_length=1)
    cc = serializers.ListField(child=serializers.EmailField(), required=False, default=list)
    subject = serializers.CharField(required=False, allow_blank=True, max_length=MAX_SUBJECT)
    body = serializers.CharField(required=False, allow_blank=True, default="")


# ── Endpoints ────────────────────────────────────────────────────────────────

def _send(operation, *args):
    try:
        return Response(operation(*args), status=status.HTTP_201_CREATED)
    except services.SendError as exc:
        return error_response(str(exc))


@api_view(["POST"])
@jwt_required
def email_send(request):
    return _send(services.send_email, request.user_id, validate(SendSerializer, request.data))


@api_view(["POST"])
@jwt_required
def email_reply(request, email_id):
    return _send(services.reply_email, request.user_id, email_id, validate(ReplySerializer, request.data))


@api_view(["POST"])
@jwt_required
def email_forward(request, email_id):
    return _send(services.forward_email, request.user_id, email_id, validate(ForwardSerializer, request.data))
