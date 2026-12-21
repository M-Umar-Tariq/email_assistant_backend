
from django.urls import path
from . import view

urlpatterns = [
    # Bulk Email Operations
    path("delete-all/", view.email_delete_all, name="email-delete-all"),
    path("mark-all-read/", view.email_mark_all_read, name="email-mark-all-read"),
    path("mark-all-unread/", view.email_mark_all_unread, name="email-mark-all-unread"),
    path("bulk-archive/", view.email_bulk_archive, name="email-bulk-archive"),
    path("bulk-trash/", view.email_bulk_trash, name="email-bulk-trash"),
    path("bulk-spam/", view.email_bulk_spam, name="email-bulk-spam"),
    path("bulk-restore/", view.email_bulk_move_to_inbox, name="email-bulk-move-to-inbox"),
    path("bulk-delete/", view.email_bulk_delete, name="email-bulk-delete"),
    path("bulk-update/", view.email_bulk_update, name="email-bulk-update"),
    path("bulk-snooze/", view.email_bulk_snooze, name="email-bulk-snooze"),

    # Email Sending
    path("send/", view.email_send, name="email-send"),

    # Individual Email Operations
    path("update/<str:email_id>/", view.email_update, name="email-update"),
    path("snooze/<str:email_id>/", view.email_snooze, name="email-snooze"),
    path("archive/<str:email_id>/", view.email_archive, name="email-archive"),
    path("trash/<str:email_id>/", view.email_trash, name="email-trash"),
    path("spam/<str:email_id>/", view.email_spam, name="email-spam"),
    path("restore/<str:email_id>/", view.email_move_to_inbox, name="email-move-to-inbox"),
    path("delete/<str:email_id>/", view.email_delete, name="email-delete"),
    path("reply/<str:email_id>/", view.email_reply, name="email-reply"),
    path("forward/<str:email_id>/", view.email_forward, name="email-forward"),

    # Thread Operations
    path(
        "delete-thread-reply/<str:email_id>/<int:reply_index>/",
        view.email_delete_thread_reply,
        name="email-delete-thread-reply"
    ),
    path(
        "delete-sent-reply/<str:email_id>/<int:reply_index>/",
        view.email_delete_sent_reply,
        name="email-delete-sent-reply"
    ),

    # Email Listing and Analytics
    path("list/", view.email_list, name="email-list"),
    path("stats/", view.email_stats, name="email-stats"),
    path("folder-counts/", view.email_folder_counts, name="email-folder-counts"),
    path("senders/", view.email_unique_senders, name="email-unique-senders"),

    # Email Details and Attachments
    path("detail/<str:email_id>/", view.email_detail, name="email-detail"),
    path(
        "attachment/<str:email_id>/<int:attachment_index>/",
        view.email_attachment_download,
        name="email-attachment-download"
    ),
]
