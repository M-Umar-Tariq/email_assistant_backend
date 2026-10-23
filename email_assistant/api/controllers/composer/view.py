from rest_framework import status
from rest_framework.decorators import api_view
from rest_framework.response import Response

from api.authentication import jwt_required
from api.http import body, error_response
from . import services


def _text(request) -> str:
    return str(body(request).get("text") or "").strip()


@api_view(["POST"])
@jwt_required
def generate(request):
    data = body(request)
    draft = services.generate_draft(
        request.user_id,
        to=str(data.get("to") or ""),
        subject=str(data.get("subject") or ""),
        context=str(data.get("context") or ""),
        tone=str(data.get("tone") or "formal"),
        sender_name=str(data.get("sender_name") or ""),
    )
    return Response({"draft": draft})


@api_view(["POST"])
@jwt_required
def rewrite(request):
    text = _text(request)
    if not text:
        return error_response("text is required")
    data = body(request)
    return Response({"rewritten": services.rewrite(text, str(data.get("action") or "polish"), data.get("target_language"))})


@api_view(["POST"])
@jwt_required
def proofread(request):
    text = _text(request)
    if not text:
        return error_response("text is required")
    return Response(services.proofread(text))


@api_view(["GET"])
@jwt_required
def contact_intelligence(request):
    address = (request.query_params.get("email") or "").strip()
    if not address:
        return error_response("email param is required")
    data = services.contact_intelligence(request.user_id, address)
    return Response(data) if data else error_response("Contact not found", status.HTTP_404_NOT_FOUND)
