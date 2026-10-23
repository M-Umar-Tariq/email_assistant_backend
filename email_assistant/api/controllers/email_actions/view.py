"""HTTP layer for organising email, one email at a time or in bulk."""

from rest_framework import serializers, status
from rest_framework.decorators import api_view
from rest_framework.response import Response

from api.authentication import jwt_required
from api.controllers.inbox.services import get_email
from api.http import body, error_response, query_str, validate
from . import services

NOT_FOUND = "Email not found"
MAX_HOURS = 24 * 365
MAX_BULK = 5000


# ── Request validation ───────────────────────────────────────────────────────

class EmailUpdateSerializer(serializers.Serializer):
    read = serializers.BooleanField(required=False)
    starred = serializers.BooleanField(required=False)
    labels = serializers.ListField(child=serializers.CharField(max_length=128), required=False, max_length=50)

    def validate(self, attrs):
        if not attrs:
            raise serializers.ValidationError("Provide at least one of: read, starred, labels.")
        return attrs


class SnoozeSerializer(serializers.Serializer):
    hours = serializers.IntegerField(min_value=1, max_value=MAX_HOURS)


class BulkIdsSerializer(serializers.Serializer):
    email_ids = serializers.ListField(child=serializers.CharField(), min_length=1, max_length=MAX_BULK)


class BulkUpdateSerializer(BulkIdsSerializer):
    read = serializers.BooleanField(required=False)
    starred = serializers.BooleanField(required=False)

    def validate(self, attrs):
        if "read" not in attrs and "starred" not in attrs:
            raise serializers.ValidationError("Provide at least one of: read, starred.")
        return attrs


class BulkSnoozeSerializer(BulkIdsSerializer):
    hours = serializers.IntegerField(min_value=1, max_value=MAX_HOURS)


class MailboxScopeSerializer(serializers.Serializer):
    mailbox_id = serializers.CharField(required=False, allow_null=True, allow_blank=True)


# ── One email at a time ──────────────────────────────────────────────────────

@api_view(["PATCH"])
@jwt_required
def email_update(request, email_id):
    changes = validate(EmailUpdateSerializer, request.data)
    if not services.update_emails(request.user_id, [email_id], changes)["processed"]:
        return error_response(NOT_FOUND, status.HTTP_404_NOT_FOUND)
    return Response(get_email(request.user_id, email_id))


@api_view(["POST"])
@jwt_required
def email_snooze(request, email_id):
    hours = validate(SnoozeSerializer, request.data)["hours"]
    if not services.snooze_emails(request.user_id, [email_id], hours)["processed"]:
        return error_response(NOT_FOUND, status.HTTP_404_NOT_FOUND)
    return Response(get_email(request.user_id, email_id))


def _move(request, email_id, action: str, done: str):
    if not services.move_emails(request.user_id, [email_id], action)["processed"]:
        return error_response(NOT_FOUND, status.HTTP_404_NOT_FOUND)
    return Response({"status": done})


@api_view(["POST"])
@jwt_required
def email_archive(request, email_id):
    return _move(request, email_id, "archive", "archived")


@api_view(["POST"])
@jwt_required
def email_trash(request, email_id):
    return _move(request, email_id, "trash", "trashed")


@api_view(["POST"])
@jwt_required
def email_spam(request, email_id):
    return _move(request, email_id, "spam", "spam")


@api_view(["POST"])
@jwt_required
def email_move_to_inbox(request, email_id):
    return _move(request, email_id, "inbox", "moved_to_inbox")


@api_view(["POST"])
@jwt_required
def email_delete(request, email_id):
    if not services.delete_emails(request.user_id, [email_id])["processed"]:
        return error_response(NOT_FOUND, status.HTTP_404_NOT_FOUND)
    return Response({"status": "deleted"})


@api_view(["DELETE"])
@jwt_required
def email_delete_thread_reply(request, email_id, reply_index):
    email = services.delete_thread_message(request.user_id, email_id, "thread_replies", reply_index)
    return Response(email) if email else error_response("Not found", status.HTTP_404_NOT_FOUND)


@api_view(["DELETE"])
@jwt_required
def email_delete_sent_reply(request, email_id, reply_index):
    email = services.delete_thread_message(request.user_id, email_id, "sent_replies", reply_index)
    return Response(email) if email else error_response("Not found", status.HTTP_404_NOT_FOUND)


# ── Many at once: one request, one database update, one IMAP session ─────────

def _bulk_ids(request) -> list[str]:
    return validate(BulkIdsSerializer, body(request))["email_ids"]


@api_view(["POST"])
@jwt_required
def email_bulk_archive(request):
    return Response(services.move_emails(request.user_id, _bulk_ids(request), "archive"))


@api_view(["POST"])
@jwt_required
def email_bulk_trash(request):
    return Response(services.move_emails(request.user_id, _bulk_ids(request), "trash"))


@api_view(["POST"])
@jwt_required
def email_bulk_spam(request):
    return Response(services.move_emails(request.user_id, _bulk_ids(request), "spam"))


@api_view(["POST"])
@jwt_required
def email_bulk_move_to_inbox(request):
    return Response(services.move_emails(request.user_id, _bulk_ids(request), "inbox"))


@api_view(["POST"])
@jwt_required
def email_bulk_delete(request):
    return Response(services.delete_emails(request.user_id, _bulk_ids(request)))


@api_view(["POST"])
@jwt_required
def email_bulk_update(request):
    data = validate(BulkUpdateSerializer, body(request))
    changes = {key: data[key] for key in ("read", "starred") if key in data}
    return Response(services.update_emails(request.user_id, data["email_ids"], changes))


@api_view(["POST"])
@jwt_required
def email_bulk_snooze(request):
    data = validate(BulkSnoozeSerializer, body(request))
    return Response(services.snooze_emails(request.user_id, data["email_ids"], data["hours"]))


# ── Whole inbox ──────────────────────────────────────────────────────────────

def _scope_mailbox(request) -> str | None:
    mailbox_id = validate(MailboxScopeSerializer, body(request)).get("mailbox_id")
    return mailbox_id or query_str(request, "mailbox_id")


@api_view(["POST"])
@jwt_required
def email_mark_all_read(request):
    return Response(services.mark_all(request.user_id, True, _scope_mailbox(request)))


@api_view(["POST"])
@jwt_required
def email_mark_all_unread(request):
    return Response(services.mark_all(request.user_id, False, _scope_mailbox(request)))


@api_view(["POST"])
@jwt_required
def email_delete_all(request):
    return Response(services.delete_all_emails(request.user_id))
