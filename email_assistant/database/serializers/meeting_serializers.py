"""Meeting and calendar event serializers."""

from rest_framework import serializers


class MeetingCreateSerializer(serializers.Serializer):
    title = serializers.CharField(max_length=500, required=False, default="Meeting")
    start = serializers.DateTimeField()
    end = serializers.DateTimeField()
    location = serializers.CharField(max_length=500, required=False, allow_null=True, allow_blank=True)
    meeting_link = serializers.CharField(max_length=2000, required=False, allow_null=True, allow_blank=True)
    attendees = serializers.ListField(child=serializers.CharField(), required=False, default=list)
    notes = serializers.CharField(max_length=4000, required=False, allow_blank=True, default="")
    mailbox_id = serializers.CharField(required=False, allow_null=True, allow_blank=True)


class MeetingUpdateSerializer(serializers.Serializer):
    title = serializers.CharField(max_length=500, required=False)
    start = serializers.DateTimeField(required=False)
    end = serializers.DateTimeField(required=False)
    location = serializers.CharField(max_length=500, required=False, allow_null=True, allow_blank=True)
    meeting_link = serializers.CharField(max_length=2000, required=False, allow_null=True, allow_blank=True)
    attendees = serializers.ListField(child=serializers.CharField(), required=False)
    notes = serializers.CharField(max_length=4000, required=False, allow_blank=True)
    mailbox_id = serializers.CharField(required=False, allow_null=True, allow_blank=True)


class MeetingOutputSerializer(serializers.Serializer):
    id = serializers.CharField()
    title = serializers.CharField()
    start = serializers.CharField()
    end = serializers.CharField()
    location = serializers.CharField(allow_null=True)
    meeting_link = serializers.CharField(allow_null=True)
    attendees = serializers.ListField(child=serializers.CharField())
    notes = serializers.CharField()
    source = serializers.CharField()
    email_id = serializers.CharField(allow_null=True)
    mailbox_id = serializers.CharField(allow_null=True)
    conflict = serializers.BooleanField()

