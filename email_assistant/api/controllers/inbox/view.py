"""HTTP layer for browsing the mailbox."""

import base64
from datetime import datetime

from django.http import HttpResponse
from django.utils.http import content_disposition_header
from rest_framework import status
from rest_framework.decorators import api_view
from rest_framework.exceptions import ValidationError
from rest_framework.response import Response

from api.authentication import jwt_required
from api.http import error_response, query_bool, query_int, query_str
from . import services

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
    return [part.strip() for part in (request.query_params.get(name) or "").split(separator) if part.strip()]


@api_view(["GET"])
@jwt_required
def email_list(request):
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
    }
    limit = query_int(request, "limit", 50, minimum=1, maximum=500)
    offset = query_int(request, "offset", 0, minimum=0, maximum=1_000_000)
    return Response(services.list_emails(request.user_id, filters, limit, offset))


@api_view(["GET"])
@jwt_required
def email_stats(request):
    return Response(services.email_stats(request.user_id, query_str(request, "mailbox_id")))


@api_view(["GET"])
@jwt_required
def email_folder_counts(request):
    return Response(services.folder_counts(request.user_id, query_str(request, "mailbox_id")))


@api_view(["GET"])
@jwt_required
def email_unique_senders(request):
    return Response(services.unique_senders(request.user_id, query_str(request, "mailbox_id")))


@api_view(["GET"])
@jwt_required
def email_detail(request, email_id):
    email = services.get_email(request.user_id, email_id)
    return Response(email) if email else error_response(NOT_FOUND, status.HTTP_404_NOT_FOUND)


@api_view(["GET"])
@jwt_required
def email_attachment_download(request, email_id, attachment_index):
    attachment = services.get_attachment(request.user_id, email_id, attachment_index)
    if not attachment:
        return error_response("Attachment not found", status.HTTP_404_NOT_FOUND)
    data = base64.b64decode(attachment["data_b64"])
    response = HttpResponse(data, content_type=attachment.get("content_type") or "application/octet-stream")
    response["Content-Disposition"] = content_disposition_header(True, attachment["filename"])
    response["Content-Length"] = str(len(data))
    return response
