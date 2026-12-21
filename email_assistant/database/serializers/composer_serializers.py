"""Composer request and response serializers."""

from rest_framework import serializers


class ComposeGenerateSerializer(serializers.Serializer):
    to = serializers.CharField(required=False, allow_blank=True, default="")
    subject = serializers.CharField(required=False, allow_blank=True, default="")
    context = serializers.CharField(required=False, allow_blank=True, default="")
    prompt = serializers.CharField(required=False, allow_blank=True, default="")
    tone = serializers.CharField(max_length=50, required=False, allow_blank=True, default="formal")
    sender_name = serializers.CharField(max_length=150, required=False, allow_blank=True, default="")


class ComposeRewriteSerializer(serializers.Serializer):
    text = serializers.CharField(required=False, allow_blank=True, default="")
    body = serializers.CharField(required=False, allow_blank=True, default="")
    action = serializers.ChoiceField(
        choices=["shorten", "polish", "rewrite"],
        required=False,
        default="polish",
    )

