"""Email request, action, and outbox serializers."""

from rest_framework import serializers


class EmailUpdateSerializer(serializers.Serializer):
    read = serializers.BooleanField(
        required=False,
        allow_null=True,
    )
    starred = serializers.BooleanField(
        required=False,
        allow_null=True,
    )
    labels = serializers.ListField(
        child=serializers.CharField(max_length=128),
        required=False,
    )

    def validate(self, attrs):
        if not attrs:
            raise serializers.ValidationError(
                "Provide at least one of 'read', 'starred' or 'labels' to update."
            )
        return attrs


class SnoozeSerializer(serializers.Serializer):
    hours = serializers.IntegerField(
        min_value=1,
        max_value=24 * 365,
        required=False,
        default=24,
    )


class BulkIdsSerializer(serializers.Serializer):
    email_ids = serializers.ListField(
        child=serializers.CharField(),
        allow_empty=True,
        required=False,
        default=list,
    )


class BulkUpdateSerializer(BulkIdsSerializer):
    read = serializers.BooleanField(
        required=False,
        allow_null=True,
    )
    starred = serializers.BooleanField(
        required=False,
        allow_null=True,
    )

    def validate(self, attrs):
        if attrs.get("read") is None and attrs.get("starred") is None:
            raise serializers.ValidationError(
                "Provide at least one of 'read' or 'starred' to update."
            )
        return attrs


class BulkSnoozeSerializer(BulkIdsSerializer):
    hours = serializers.IntegerField(
        min_value=1,
        max_value=24 * 365,
        required=False,
        default=24,
    )


class MailboxScopeSerializer(serializers.Serializer):
    mailbox_id = serializers.CharField(
        required=False,
        allow_null=True,
        allow_blank=True,
    )


class SendSerializer(serializers.Serializer):
    mailbox_id = serializers.CharField()
    to = serializers.ListField(
        child=serializers.EmailField(),
        allow_empty=False,
    )
    cc = serializers.ListField(
        child=serializers.EmailField(),
        required=False,
        default=list,
    )
    subject = serializers.CharField(
        max_length=500,
        required=False,
        allow_blank=True,
        default="",
    )
    body = serializers.CharField(allow_blank=True, default="")


class ReplySerializer(serializers.Serializer):
    mailbox_id = serializers.CharField(
        required=False,
        allow_null=True,
        allow_blank=True,
    )
    to = serializers.ListField(
        child=serializers.EmailField(),
        required=False,
        default=list,
    )
    cc = serializers.ListField(
        child=serializers.EmailField(),
        required=False,
        default=list,
    )
    subject = serializers.CharField(
        max_length=500,
        required=False,
        allow_blank=True,
        default="",
    )
    body = serializers.CharField(allow_blank=True, default="")


class ForwardSerializer(serializers.Serializer):
    mailbox_id = serializers.CharField(
        required=False,
        allow_null=True,
        allow_blank=True,
    )
    to = serializers.ListField(
        child=serializers.EmailField(),
        allow_empty=False,
    )
    cc = serializers.ListField(
        child=serializers.EmailField(),
        required=False,
        default=list,
    )
    subject = serializers.CharField(
        max_length=500,
        required=False,
        allow_blank=True,
        default="",
    )
    body = serializers.CharField(
        required=False,
        allow_blank=True,
        default="",
    )

