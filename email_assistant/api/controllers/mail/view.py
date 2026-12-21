"""HTTP layer for browsing emails and downloading attachments."""

import base64
from datetime import datetime

from django.http import HttpResponse
from rest_framework.decorators import api_view
from rest_framework.exceptions import ValidationError

from api.controllers.authentication.jwt import jwt_required
from api.controllers.mail.attachment_text import safe_filename
from api.http import (
    query_bool,
    query_int,
    query_str,
)
from utils.common import ResponseHelper, JSONResponse, ErrorCode, HttpStatus, messages
from . import services

try:
    from django.utils.http import content_disposition_header
except ImportError:
    def content_disposition_header(as_attachment, filename):
        disposition = "attachment" if as_attachment else "inline"
        return f'{disposition}; filename="{filename}"'

NOT_FOUND = "Email not found"


def _query_datetime(request, name: str) -> datetime | None:
    value = query_str(request, name)
    if not value:
        return None
    try:
        return datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        raise ValidationError({name: "Must be an ISO 8601 datetime."})


def _query_list(request, name: str, separator: str) -> list[str]:
    value = request.query_params.get(name) or ""
    parts = value.split(separator)
    return [p.strip() for p in parts if p.strip()]


# List Emails
@api_view(["GET"])
@jwt_required
def email_list(request):
    try:
        user_id = request.user_id
        filters = {
            "mailbox_id": query_str(request, "mailbox_id"),
            "folder": query_str(request, "folder"),
            "inbox_preset": query_str(request, "inbox_preset"),
            "unread_only": query_bool(request, "unread_only"),
            "read_only": query_bool(request, "read_only"),
            "starred_only": query_bool(request, "starred_only"),
            "label": query_str(request, "label"),
            "subject": query_str(request, "subject"),
            "from_email": query_str(request, "from_email"),
            "keywords": query_str(request, "keywords"),
            # "|" separates phrases so a phrase may itself contain commas.
            "keywords_any": _query_list(request, "keywords_any", "|"),
            "participants": _query_list(request, "participants", ","),
            "participants_match": query_str(request, "participants_match") or "all",
            "has_attachment": query_bool(request, "has_attachment"),
            "attachment_filename": query_str(request, "attachment_filename"),
            "date_from": _query_datetime(request, "date_from"),
            "date_to": _query_datetime(request, "date_to"),
            "priority": query_str(request, "priority"),
        }
        limit = query_int(request, "limit", 50, minimum=1, maximum=500)
        offset = query_int(request, "offset", 0, minimum=0, maximum=1_000_000)

        result = services.list_emails(user_id, filters, limit, offset)
        response = ResponseHelper().success(messages.emailListSuccess, ErrorCode.success, result)
        return JSONResponse(content=response)
    except Exception as error:
        response = ResponseHelper().error(
            str(error) or messages.internalServerError,
            getattr(error, "code", ErrorCode.badRequest),
            str(error),
        )
        return JSONResponse(content=response, status=HttpStatus.badRequest.value)


# Get Email Statistics
@api_view(["GET"])
@jwt_required
def email_stats(request):
    try:
        user_id = request.user_id
        mailbox_id = query_str(request, "mailbox_id")
        result = services.email_stats(user_id, mailbox_id)
        response = ResponseHelper().success(messages.success, ErrorCode.success, result)
        return JSONResponse(content=response)
    except Exception as error:
        response = ResponseHelper().error(
            str(error) or messages.internalServerError,
            getattr(error, "code", ErrorCode.internalServerError),
            str(error),
        )
        return JSONResponse(content=response)


# Get Email Folder Counts
@api_view(["GET"])
@jwt_required
def email_folder_counts(request):
    try:
        user_id = request.user_id
        mailbox_id = query_str(request, "mailbox_id")
        result = services.folder_counts(user_id, mailbox_id)
        response = ResponseHelper().success(messages.success, ErrorCode.success, result)
        return JSONResponse(content=response)
    except Exception as error:
        response = ResponseHelper().error(
            str(error) or messages.internalServerError,
            getattr(error, "code", ErrorCode.internalServerError),
            str(error),
        )
        return JSONResponse(content=response)


# Get Unique Senders
@api_view(["GET"])
@jwt_required
def email_unique_senders(request):
    try:
        user_id = request.user_id
        mailbox_id = query_str(request, "mailbox_id")
        result = services.unique_senders(user_id, mailbox_id)
        response = ResponseHelper().success(messages.success, ErrorCode.success, result)
        return JSONResponse(content=response)
    except Exception as error:
        response = ResponseHelper().error(
            str(error) or messages.internalServerError,
            getattr(error, "code", ErrorCode.internalServerError),
            str(error),
        )
        return JSONResponse(content=response)


# Get Email Details
@api_view(["GET"])
@jwt_required
def email_detail(request, email_id):
    try:
        user_id = request.user_id
        email = services.get_email(user_id, email_id)
        if not email:
            response = ResponseHelper().error(NOT_FOUND, ErrorCode.notFound)
            return JSONResponse(content=response, status=HttpStatus.notFound.value)

        response = ResponseHelper().success(messages.emailDetailSuccess, ErrorCode.success, email)
        return JSONResponse(content=response)
    except Exception as error:
        response = ResponseHelper().error(
            str(error) or messages.internalServerError,
            getattr(error, "code", ErrorCode.internalServerError),
            str(error),
        )
        return JSONResponse(content=response)


# Download Email Attachment
@api_view(["GET"])
@jwt_required
def email_attachment_download(request, email_id, attachment_index):
    attachment = services.get_attachment(
        request.user_id,
        email_id,
        attachment_index,
    )
    if not attachment:
        response = ResponseHelper().error("Attachment not found", ErrorCode.notFound)
        return JSONResponse(content=response, status=HttpStatus.notFound.value)

    data = base64.b64decode(attachment["data_b64"])
    content_type = attachment.get("content_type") or "application/octet-stream"
    response = HttpResponse(data, content_type=content_type)
    filename = safe_filename(attachment["filename"])
    response["Content-Disposition"] = content_disposition_header(True, filename)
    response["Content-Length"] = str(len(data))
    return response


"""HTTP layer for managing individual emails and bulk email actions."""

from rest_framework import serializers
from rest_framework.decorators import api_view
from api.controllers.authentication.jwt import jwt_required
from api.controllers.mail.services import get_email
from api.http import (
    body,
    query_str,
    validate,
)
from utils.common import ResponseHelper, JSONResponse, ErrorCode, HttpStatus, messages, build_error
from . import services

NOT_FOUND = "Email not found"
MAX_HOURS = 24 * 365
MAX_BULK = 5000


class EmailUpdateSerializer(serializers.Serializer):
    read = serializers.BooleanField(required=False)
    starred = serializers.BooleanField(required=False)
    labels = serializers.ListField(
        child=serializers.CharField(max_length=128),
        required=False,
        max_length=50,
    )

    def validate(self, attrs):
        if not attrs:
            raise serializers.ValidationError("Provide at least one of: read, starred, labels.")
        return attrs


class SnoozeSerializer(serializers.Serializer):
    hours = serializers.IntegerField(min_value=1, max_value=MAX_HOURS)


class BulkIdsSerializer(serializers.Serializer):
    email_ids = serializers.ListField(
        child=serializers.CharField(),
        min_length=1,
        max_length=MAX_BULK,
    )


class BulkUpdateSerializer(BulkIdsSerializer):
    read = serializers.BooleanField(required=False)
    starred = serializers.BooleanField(required=False)
    add_labels = serializers.ListField(
        child=serializers.CharField(max_length=128),
        required=False,
        default=list,
    )
    remove_labels = serializers.ListField(
        child=serializers.CharField(max_length=128),
        required=False,
        default=list,
    )

    def validate(self, attrs):
        has_flags = "read" in attrs or "starred" in attrs
        has_labels = bool(attrs.get("add_labels") or attrs.get("remove_labels"))
        if not (has_flags or has_labels):
            raise serializers.ValidationError("Provide flags and/or labels to apply.")
        return attrs


class BulkSnoozeSerializer(BulkIdsSerializer):
    hours = serializers.IntegerField(min_value=1, max_value=MAX_HOURS)


# Update Single Email
@api_view(["PATCH"])
@jwt_required
def email_update(request, email_id):
    try:
        data = validate(EmailUpdateSerializer, request.data)
        result = services.update_emails(
            request.user_id,
            [email_id],
            read=data.get("read"),
            starred=data.get("starred"),
            labels=data.get("labels"),
        )
        if not result["processed"]:
            response = ResponseHelper().error(NOT_FOUND, ErrorCode.notFound)
            return JSONResponse(content=response, status=HttpStatus.notFound.value)

        email = get_email(request.user_id, email_id)
        response = ResponseHelper().success(messages.emailActionSuccess, ErrorCode.success, email)
        return JSONResponse(content=response)
    except Exception as error:
        response = ResponseHelper().error(
            str(error) or messages.internalServerError,
            getattr(error, "code", ErrorCode.badRequest),
            str(error),
        )
        return JSONResponse(content=response)


# Snooze Single Email
@api_view(["POST"])
@jwt_required
def email_snooze(request, email_id):
    try:
        data = validate(SnoozeSerializer, body(request))
        hours = data["hours"]

        result = services.snooze_emails(
            request.user_id,
            [email_id],
            hours,
        )
        if not result["processed"]:
            response = ResponseHelper().error(NOT_FOUND, ErrorCode.notFound)
            return JSONResponse(content=response, status=HttpStatus.notFound.value)

        email = get_email(request.user_id, email_id)
        response = ResponseHelper().success(messages.emailActionSuccess, ErrorCode.success, email)
        return JSONResponse(content=response)
    except Exception as error:
        response = ResponseHelper().error(
            str(error) or messages.internalServerError,
            getattr(error, "code", ErrorCode.badRequest),
            str(error),
        )
        return JSONResponse(content=response)


def _move(request, email_id, action: str, done: str):
    try:
        result = services.move_emails(
            request.user_id,
            [email_id],
            action,
        )
        if not result["processed"]:
            response = ResponseHelper().error(NOT_FOUND, ErrorCode.notFound)
            return JSONResponse(content=response, status=HttpStatus.notFound.value)

        response = ResponseHelper().success(messages.emailActionSuccess, ErrorCode.success, {"status": done})
        return JSONResponse(content=response)
    except Exception as error:
        response = ResponseHelper().error(
            str(error) or messages.internalServerError,
            getattr(error, "code", ErrorCode.internalServerError),
            str(error),
        )
        return JSONResponse(content=response)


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


# Delete Email
@api_view(["POST"])
@jwt_required
def email_delete(request, email_id):
    try:
        result = services.delete_emails(
            request.user_id,
            [email_id],
        )
        if not result["processed"]:
            response = ResponseHelper().error(NOT_FOUND, ErrorCode.notFound)
            return JSONResponse(content=response, status=HttpStatus.notFound.value)

        response = ResponseHelper().success(messages.emailActionSuccess, ErrorCode.success, {"status": "deleted"})
        return JSONResponse(content=response)
    except Exception as error:
        response = ResponseHelper().error(
            str(error) or messages.internalServerError,
            getattr(error, "code", ErrorCode.internalServerError),
            str(error),
        )
        return JSONResponse(content=response)


# Delete Thread Reply
@api_view(["DELETE"])
@jwt_required
def email_delete_thread_reply(request, email_id, reply_index):
    try:
        email = services.delete_thread_reply(
            request.user_id,
            email_id,
            reply_index,
        )
        if not email:
            response = ResponseHelper().error("Reply not found", ErrorCode.notFound)
            return JSONResponse(content=response, status=HttpStatus.notFound.value)

        response = ResponseHelper().success(messages.emailActionSuccess, ErrorCode.success, email)
        return JSONResponse(content=response)
    except Exception as error:
        response = ResponseHelper().error(
            str(error) or messages.internalServerError,
            getattr(error, "code", ErrorCode.internalServerError),
            str(error),
        )
        return JSONResponse(content=response)


# Delete Sent Reply
@api_view(["DELETE"])
@jwt_required
def email_delete_sent_reply(request, email_id, reply_index):
    try:
        email = services.delete_sent_reply(
            request.user_id,
            email_id,
            reply_index,
        )
        if not email:
            response = ResponseHelper().error("Reply not found", ErrorCode.notFound)
            return JSONResponse(content=response, status=HttpStatus.notFound.value)

        response = ResponseHelper().success(messages.emailActionSuccess, ErrorCode.success, email)
        return JSONResponse(content=response)
    except Exception as error:
        response = ResponseHelper().error(
            str(error) or messages.internalServerError,
            getattr(error, "code", ErrorCode.internalServerError),
            str(error),
        )
        return JSONResponse(content=response)


def _bulk_ids(request) -> list[str]:
    data = validate(BulkIdsSerializer, body(request))
    return data["email_ids"]


def _bulk_move(request, action: str):
    try:
        ids = _bulk_ids(request)
        result = services.move_emails(
            request.user_id,
            ids,
            action,
        )
        response = ResponseHelper().success(messages.emailActionSuccess, ErrorCode.success, result)
        return JSONResponse(content=response)
    except Exception as error:
        response = ResponseHelper().error(
            str(error) or messages.internalServerError,
            getattr(error, "code", ErrorCode.badRequest),
            str(error),
        )
        return JSONResponse(content=response)


@api_view(["POST"])
@jwt_required
def email_bulk_archive(request):
    return _bulk_move(request, "archive")


@api_view(["POST"])
@jwt_required
def email_bulk_trash(request):
    return _bulk_move(request, "trash")


@api_view(["POST"])
@jwt_required
def email_bulk_spam(request):
    return _bulk_move(request, "spam")


@api_view(["POST"])
@jwt_required
def email_bulk_move_to_inbox(request):
    return _bulk_move(request, "inbox")


@api_view(["POST"])
@jwt_required
def email_bulk_delete(request):
    try:
        ids = _bulk_ids(request)
        result = services.delete_emails(
            request.user_id,
            ids,
        )
        response = ResponseHelper().success(messages.emailActionSuccess, ErrorCode.success, result)
        return JSONResponse(content=response)
    except Exception as error:
        response = ResponseHelper().error(
            str(error) or messages.internalServerError,
            getattr(error, "code", ErrorCode.badRequest),
            str(error),
        )
        return JSONResponse(content=response)


@api_view(["POST"])
@jwt_required
def email_bulk_update(request):
    try:
        data = validate(BulkUpdateSerializer, body(request))
        result = services.update_emails(
            request.user_id,
            data["email_ids"],
            read=data.get("read"),
            starred=data.get("starred"),
            add_labels=data.get("add_labels") or None,
            remove_labels=data.get("remove_labels") or None,
        )
        response = ResponseHelper().success(messages.emailActionSuccess, ErrorCode.success, result)
        return JSONResponse(content=response)
    except Exception as error:
        response = ResponseHelper().error(
            str(error) or messages.internalServerError,
            getattr(error, "code", ErrorCode.badRequest),
            str(error),
        )
        return JSONResponse(content=response)


@api_view(["POST"])
@jwt_required
def email_bulk_snooze(request):
    try:
        data = validate(BulkSnoozeSerializer, body(request))
        result = services.snooze_emails(
            request.user_id,
            data["email_ids"],
            data["hours"],
        )
        response = ResponseHelper().success(messages.emailActionSuccess, ErrorCode.success, result)
        return JSONResponse(content=response)
    except Exception as error:
        response = ResponseHelper().error(
            str(error) or messages.internalServerError,
            getattr(error, "code", ErrorCode.badRequest),
            str(error),
        )
        return JSONResponse(content=response)


def _scope_mailbox(request) -> str | None:
    data = body(request)
    body_val = data.get("mailbox_id") if isinstance(data, dict) else None
    query_val = query_str(request, "mailbox_id")
    raw = body_val or query_val
    if not raw:
        return None
    val = str(raw).strip()
    return None if not val or val.lower() == "all" else val


@api_view(["POST"])
@jwt_required
def email_mark_all_read(request):
    try:
        mailbox_id = _scope_mailbox(request)
        result = services.mark_all(
            request.user_id,
            mailbox_id=mailbox_id,
            read=True,
        )
        response = ResponseHelper().success(messages.emailActionSuccess, ErrorCode.success, result)
        return JSONResponse(content=response)
    except Exception as error:
        response = ResponseHelper().error(
            str(error) or messages.internalServerError,
            getattr(error, "code", ErrorCode.internalServerError),
            str(error),
        )
        return JSONResponse(content=response)


@api_view(["POST"])
@jwt_required
def email_mark_all_unread(request):
    try:
        mailbox_id = _scope_mailbox(request)
        result = services.mark_all(
            request.user_id,
            mailbox_id=mailbox_id,
            read=False,
        )
        response = ResponseHelper().success(messages.emailActionSuccess, ErrorCode.success, result)
        return JSONResponse(content=response)
    except Exception as error:
        response = ResponseHelper().error(
            str(error) or messages.internalServerError,
            getattr(error, "code", ErrorCode.internalServerError),
            str(error),
        )
        return JSONResponse(content=response)


@api_view(["POST"])
@jwt_required
def email_delete_all(request):
    try:
        mailbox_id = _scope_mailbox(request)
        result = services.delete_all_emails(
            request.user_id,
            mailbox_id=mailbox_id,
        )
        response = ResponseHelper().success(messages.emailActionSuccess, ErrorCode.success, result)
        return JSONResponse(content=response)
    except Exception as error:
        response = ResponseHelper().error(
            str(error) or messages.internalServerError,
            getattr(error, "code", ErrorCode.internalServerError),
            str(error),
        )
        return JSONResponse(content=response)


"""HTTP layer for sending, replying to, and forwarding emails."""

from rest_framework import serializers
from rest_framework.decorators import api_view

from api.controllers.authentication.jwt import jwt_required
from api.http import validate
from utils.common import ResponseHelper, JSONResponse, ErrorCode, HttpStatus, messages
from . import sending

MAX_SUBJECT = 998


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


def _send(operation, *args):
    try:
        result = operation(*args)
        response = ResponseHelper().success(
            messages.success,
            ErrorCode.success,
            result,
        )
        return JSONResponse(content=response, status=HttpStatus.created.value)

    except sending.SendError as exc:
        response = ResponseHelper().error(
            str(exc),
            ErrorCode.badRequest,
            str(exc),
        )
        return JSONResponse(content=response, status=HttpStatus.badRequest.value)
    except Exception as error:
        response = ResponseHelper().error(
            str(error) or messages.internalServerError,
            getattr(error, "code", ErrorCode.internalServerError),
            str(error),
        )
        return JSONResponse(content=response)


# Send New Email
@api_view(["POST"])
@jwt_required
def email_send(request):
    try:
        data = validate(SendSerializer, request.data)
        return _send(sending.send_email, request.user_id, data)
    except Exception as error:
        response = ResponseHelper().error(
            str(error) or messages.internalServerError,
            getattr(error, "code", ErrorCode.badRequest),
            str(error),
        )
        return JSONResponse(content=response, status=HttpStatus.badRequest.value)


# Reply to Existing Email
@api_view(["POST"])
@jwt_required
def email_reply(request, email_id):
    try:
        data = validate(ReplySerializer, request.data)
        return _send(sending.reply_email, request.user_id, email_id, data)
    except Exception as error:
        response = ResponseHelper().error(
            str(error) or messages.internalServerError,
            getattr(error, "code", ErrorCode.badRequest),
            str(error),
        )
        return JSONResponse(content=response, status=HttpStatus.badRequest.value)


# Forward Existing Email
@api_view(["POST"])
@jwt_required
def email_forward(request, email_id):
    try:
        data = validate(ForwardSerializer, request.data)
        return _send(sending.forward_email, request.user_id, email_id, data)
    except Exception as error:
        response = ResponseHelper().error(
            str(error) or messages.internalServerError,
            getattr(error, "code", ErrorCode.badRequest),
            str(error),
        )
        return JSONResponse(content=response, status=HttpStatus.badRequest.value)
