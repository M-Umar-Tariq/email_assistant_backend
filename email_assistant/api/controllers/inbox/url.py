"""Routes for browsing the mailbox (mounted under /api/emails/)."""

from django.urls import path

from . import view

urlpatterns = [
    path("", view.email_list, name="email-list"),
    path("stats/", view.email_stats, name="email-stats"),
    path("folder-counts/", view.email_folder_counts, name="email-folder-counts"),
    path("unique-senders/", view.email_unique_senders, name="email-unique-senders"),
    path("<str:email_id>/", view.email_detail, name="email-detail"),
    path("<str:email_id>/attachments/<int:attachment_index>/download/",
         view.email_attachment_download, name="email-attachment-download"),
]
