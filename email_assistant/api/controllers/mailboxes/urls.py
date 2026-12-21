
from django.urls import path
from . import view

urlpatterns = [
    # Mailbox Management
    path("list/", view.mailbox_list_create, name="mailbox-list-create"),
    path("detail/<str:mailbox_id>/", view.mailbox_detail, name="mailbox-detail"),

    # Google OAuth Authentication
    path("google-auth/", view.mailbox_google_start, name="mailbox-google-start"),
    path("google-callback/", view.mailbox_google_callback, name="mailbox-google-callback"),

    # Mailbox Synchronization
    path("sync/<str:mailbox_id>/", view.mailbox_sync, name="mailbox-sync"),
    path("stop-sync/<str:mailbox_id>/", view.mailbox_stop_sync, name="mailbox-stop-sync"),
]
