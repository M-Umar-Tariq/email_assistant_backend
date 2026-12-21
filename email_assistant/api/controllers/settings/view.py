"""HTTP layer for user settings and email relabeling."""

from rest_framework import serializers
from rest_framework.decorators import api_view
from api.controllers.authentication.jwt import jwt_required
from api.http import validate
from utils.common import ResponseHelper, JSONResponse, ErrorCode, HttpStatus, messages
from . import services
from .services import AUTO_SYNC_CHOICES

MAX_LABEL_RULES = 12


class SettingsUpdateSerializer(serializers.Serializer):
    daily_briefing = serializers.BooleanField(required=False)
    slack_digest = serializers.BooleanField(required=False)
    critical_alerts = serializers.BooleanField(required=False)
    ai_suggestions = serializers.BooleanField(required=False)
    auto_labeling = serializers.BooleanField(required=False)
    ai_auto_label = serializers.BooleanField(required=False)
    ai_priority_filter = serializers.BooleanField(required=False)
    thread_summaries = serializers.BooleanField(required=False)
    sync_range_months = serializers.IntegerField(required=False, min_value=1, max_value=60)
    occupation = serializers.CharField(required=False, allow_blank=True, max_length=500)
    important_emails_notes = serializers.CharField(required=False, allow_blank=True, max_length=4000)
    draft_style_notes = serializers.CharField(required=False, allow_blank=True, max_length=4000)
    ai_label_rules = serializers.ListField(child=serializers.DictField(), required=False)
    onboarding_completed = serializers.BooleanField(required=False)
    user_context = serializers.CharField(required=False, allow_blank=True, max_length=2000)
    theme = serializers.ChoiceField(choices=["system", "light", "dark"], required=False)
    density = serializers.ChoiceField(choices=["comfortable", "compact"], required=False)
    timezone = serializers.CharField(required=False, max_length=64)
    auto_sync_minutes = serializers.ChoiceField(choices=AUTO_SYNC_CHOICES, required=False)
    auto_sync_interval = serializers.ChoiceField(choices=AUTO_SYNC_CHOICES, required=False)

    def validate(self, attrs):
        if "auto_sync_interval" in attrs and "auto_sync_minutes" not in attrs:
            attrs["auto_sync_minutes"] = attrs["auto_sync_interval"]
        return attrs

    def validate_ai_label_rules(self, value):
        rules = []
        seen = set()
        for item in value[:MAX_LABEL_RULES]:
            if isinstance(item, str):
                name = item.strip()[:128]
                instruction = ""
            elif isinstance(item, dict):
                name = str(item.get("name", "")).strip()[:128]
                instruction = str(item.get("instruction", "")).strip()[:2000]
            else:
                continue
            if not name or name.lower() in seen:
                continue
            seen.add(name.lower())
            rules.append({"name": name, "instruction": instruction})
        return rules


# Get or Update User Settings
@api_view(["GET", "PATCH"])
@jwt_required
def settings_view(request):
    try:
        user_id = request.user_id

        if request.method == "PATCH":
            data = validate(SettingsUpdateSerializer, request.data)
            result = services.update_settings(user_id, data)
            response = ResponseHelper().success(
                messages.success,
                ErrorCode.success,
                result,
            )
            return JSONResponse(content=response)

        result = services.get_settings(user_id)
        response = ResponseHelper().success(
            messages.success,
            ErrorCode.success,
            result,
        )
        return JSONResponse(content=response)

    except Exception as error:
        response = ResponseHelper().error(
            str(error) or messages.internalServerError,
            getattr(error, "code", ErrorCode.badRequest),
            str(error),
        )
        return JSONResponse(content=response)


# Relabel All Inbox Emails
@api_view(["POST"])
@jwt_required
def relabel_emails(request):
    try:
        user_id = request.user_id
        result = services.trigger_relabel(user_id)

        response = ResponseHelper().success(
            messages.success,
            ErrorCode.success,
            result,
        )
        return JSONResponse(content=response, status=202)

    except Exception as error:
        response = ResponseHelper().error(
            str(error) or messages.internalServerError,
            getattr(error, "code", ErrorCode.internalServerError),
            str(error),
        )
        return JSONResponse(content=response)
