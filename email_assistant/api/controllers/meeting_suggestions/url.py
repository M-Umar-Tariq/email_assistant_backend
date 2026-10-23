"""Routes for detected-meeting suggestions (mounted under /api/emails/)."""

from django.urls import path

from . import view

urlpatterns = [
    path("with-meetings/", view.emails_with_meetings, name="email-with-meetings"),
    path("<str:email_id>/add-meeting/", view.add_meeting, name="email-add-meeting"),
    path("<str:email_id>/dismiss-meeting/", view.dismiss_meeting, name="email-dismiss-meeting"),
]
