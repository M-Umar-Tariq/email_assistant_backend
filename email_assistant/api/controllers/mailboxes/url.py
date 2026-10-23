"""Routes for connecting and managing mailboxes, and running a sync."""

from django.urls import path
from . import view

urlpatterns = [
    path("", view.mailbox_list_create, name="mailbox-list-create"),
    path("google/start/", view.mailbox_google_start, name="mailbox-google-start"),
    path("google/callback/", view.mailbox_google_callback, name="mailbox-google-callback"),
    path("<str:mailbox_id>/", view.mailbox_detail, name="mailbox-detail"),
    path("<str:mailbox_id>/sync/", view.mailbox_sync, name="mailbox-sync"),
    path("<str:mailbox_id>/stop-sync/", view.mailbox_stop_sync, name="mailbox-stop-sync"),
]
