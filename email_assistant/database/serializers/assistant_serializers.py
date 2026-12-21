"""AI Assistant request and response serializers."""

from rest_framework import serializers


class AssistantAskSerializer(serializers.Serializer):
    query = serializers.CharField(required=False, allow_blank=True)
    message = serializers.CharField(required=False, allow_blank=True)
    mailbox_id = serializers.CharField(required=False, allow_null=True, allow_blank=True)
    history = serializers.ListField(child=serializers.DictField(), required=False, default=list)
    timezone = serializers.CharField(max_length=50, required=False, allow_null=True, allow_blank=True)

    def validate(self, attrs):
        query = (attrs.get("query") or attrs.get("message") or "").strip()
        if not query:
            raise serializers.ValidationError("A non-empty query or message is required.")
        attrs["resolved_query"] = query
        return attrs


class AssistantActionExecuteSerializer(serializers.Serializer):
    action = serializers.DictField(required=True)

