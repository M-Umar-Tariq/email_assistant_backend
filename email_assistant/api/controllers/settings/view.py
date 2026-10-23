from rest_framework import serializers, status
from rest_framework.decorators import api_view
from rest_framework.response import Response

from api.authentication import jwt_required

from api.http import validate
from api.utils.background import run_in_background
from . import services


# ── Request validation ───────────────────────────────────────────────────────

MAX_LABEL_RULES = 12


class SettingsUpdateSerializer(serializers.Serializer):
    daily_briefing = serializers.BooleanField(required=False)
    slack_digest = serializers.BooleanField(required=False)
    critical_alerts = serializers.BooleanField(required=False)
    ai_suggestions = serializers.BooleanField(required=False)
    auto_labeling = serializers.BooleanField(required=False)
    thread_summaries = serializers.BooleanField(required=False)
    sync_range_months = serializers.IntegerField(required=False, min_value=1, max_value=60)
    occupation = serializers.CharField(required=False, allow_blank=True, max_length=500)
    important_emails_notes = serializers.CharField(required=False, allow_blank=True, max_length=4000)
    draft_style_notes = serializers.CharField(required=False, allow_blank=True, max_length=4000)
    ai_label_rules = serializers.ListField(child=serializers.DictField(), required=False)
    onboarding_completed = serializers.BooleanField(required=False)

    def validate_ai_label_rules(self, value):
        rules = []
        seen = set()
        for item in value[:MAX_LABEL_RULES]:
            name = str(item.get("name", "")).strip()[:128]
            if not name or name.lower() in seen:
                continue
            seen.add(name.lower())
            rules.append({"name": name, "instruction": str(item.get("instruction", "")).strip()[:2000]})
        return rules


# ── Endpoints ────────────────────────────────────────────────────────────────


@api_view(["GET", "PATCH"])
@jwt_required
def settings_view(request):
    if request.method == "PATCH":
        data = validate(SettingsUpdateSerializer, request.data)
        return Response(services.update_settings(request.user_id, data))
    return Response(services.get_settings(request.user_id))


@api_view(["POST"])
@jwt_required
def relabel_emails(request):
    """Start re-classifying all inbox emails; returns how many will be processed."""
    count = services.count_relabel_targets(request.user_id)
    if count:
        run_in_background(services.relabel_all_emails, request.user_id)
    return Response({"updated": count, "status": "started" if count else "nothing_to_do"},
                    status=status.HTTP_202_ACCEPTED)
