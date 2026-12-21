"""Feedback request and response serializers."""

from rest_framework import serializers


class FeedbackCreateSerializer(serializers.Serializer):
    message = serializers.CharField(max_length=8000)
    category = serializers.ChoiceField(
        choices=["bug", "idea", "general"],
        required=False,
        default="general",
    )


class FeedbackOutputSerializer(serializers.Serializer):
    id = serializers.CharField()
    user_id = serializers.CharField()
    user_email = serializers.EmailField(required=False)
    user_name = serializers.CharField(required=False, allow_blank=True)
    category = serializers.CharField()
    message = serializers.CharField()
    created_at = serializers.DateTimeField()

