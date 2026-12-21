"""Mailbox request and response serializers."""

from rest_framework import serializers


class MailboxCreateSerializer(serializers.Serializer):
    name = serializers.CharField(max_length=100)
    email = serializers.EmailField()
    color = serializers.CharField(
        max_length=20,
        required=False,
        default="#3b82f6",
    )
    imap_host = serializers.CharField()
    imap_port = serializers.IntegerField(
        min_value=1,
        max_value=65535,
        required=False,
        default=993,
    )
    imap_secure = serializers.BooleanField(
        required=False,
        default=True,
    )
    smtp_host = serializers.CharField()
    smtp_port = serializers.IntegerField(
        min_value=1,
        max_value=65535,
        required=False,
        default=587,
    )
    smtp_secure = serializers.BooleanField(
        required=False,
        default=True,
    )
    username = serializers.CharField()
    password = serializers.CharField(write_only=True)


class MailboxUpdateSerializer(serializers.Serializer):
    name = serializers.CharField(
        max_length=100,
        required=False,
    )
    color = serializers.CharField(
        max_length=20,
        required=False,
    )


class SyncRequestSerializer(serializers.Serializer):
    initial_sync = serializers.ChoiceField(
        choices=["1_week", "1_month", "3_months", "6_months", "1_year", "all"],
        required=False,
        default="1_month",
    )
    limit = serializers.IntegerField(
        min_value=1,
        max_value=10000,
        required=False,
        default=500,
    )


class MailboxOutputSerializer(serializers.Serializer):
    id = serializers.CharField()
    name = serializers.CharField()
    email = serializers.EmailField()
    color = serializers.CharField()
    provider = serializers.CharField()
    auth_type = serializers.CharField()
    imap_host = serializers.CharField()
    imap_port = serializers.IntegerField()
    imap_secure = serializers.BooleanField()
    smtp_host = serializers.CharField()
    smtp_port = serializers.IntegerField()
    smtp_secure = serializers.BooleanField()
    username = serializers.CharField()
    last_sync_at = serializers.DateTimeField(allow_null=True)
    last_sync_error = serializers.CharField(allow_null=True)
    sync_status = serializers.CharField()
    sync_total_fetched = serializers.IntegerField()
    sync_processed = serializers.IntegerField()
    created_at = serializers.DateTimeField()
    total_emails = serializers.IntegerField(required=False)
    unread = serializers.IntegerField(required=False)

