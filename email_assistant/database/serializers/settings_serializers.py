"""Settings request serializers."""

from rest_framework import serializers


class SettingsUpdateSerializer(serializers.Serializer):
    daily_briefing = serializers.BooleanField(
        required=False,
    )
    slack_digest = serializers.BooleanField(
        required=False,
    )
    critical_alerts = serializers.BooleanField(
        required=False,
    )
    ai_suggestions = serializers.BooleanField(
        required=False,
    )
    auto_labeling = serializers.BooleanField(
        required=False,
    )
    thread_summaries = serializers.BooleanField(
        required=False,
    )
    sync_range_months = serializers.IntegerField(
        min_value=1,
        max_value=36,
        required=False,
    )
    auto_sync_minutes = serializers.ChoiceField(
        choices=[0, 5, 15, 30, 60, 180, 360, 720, 1440],
        required=False,
    )
    occupation = serializers.CharField(
        max_length=200,
        required=False,
        allow_blank=True,
    )
    important_emails_notes = serializers.CharField(
        max_length=2000,
        required=False,
        allow_blank=True,
    )
    draft_style_notes = serializers.CharField(
        max_length=2000,
        required=False,
        allow_blank=True,
    )
    ai_label_rules = serializers.ListField(
        child=serializers.DictField(),
        required=False,
    )
    onboarding_completed = serializers.BooleanField(
        required=False,
    )

