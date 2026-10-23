"""Routes for sending email (mounted under /api/emails/)."""

from django.urls import path

from . import view

urlpatterns = [
    path("send/", view.email_send, name="email-send"),
    path("<str:email_id>/reply/", view.email_reply, name="email-reply"),
    path("<str:email_id>/forward/", view.email_forward, name="email-forward"),
]
