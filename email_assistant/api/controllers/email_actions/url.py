"""Routes for organising email (mounted under /api/emails/)."""

from django.urls import path

from . import view

urlpatterns = [
    path("delete-all/", view.email_delete_all, name="email-delete-all"),
    path("mark-all-read/", view.email_mark_all_read, name="email-mark-all-read"),
    path("mark-all-unread/", view.email_mark_all_unread, name="email-mark-all-unread"),
    path("bulk/archive/", view.email_bulk_archive, name="email-bulk-archive"),
    path("bulk/trash/", view.email_bulk_trash, name="email-bulk-trash"),
    path("bulk/spam/", view.email_bulk_spam, name="email-bulk-spam"),
    path("bulk/move-to-inbox/", view.email_bulk_move_to_inbox, name="email-bulk-move-to-inbox"),
    path("bulk/delete/", view.email_bulk_delete, name="email-bulk-delete"),
    path("bulk/update/", view.email_bulk_update, name="email-bulk-update"),
    path("bulk/snooze/", view.email_bulk_snooze, name="email-bulk-snooze"),
    path("<str:email_id>/update/", view.email_update, name="email-update"),
    path("<str:email_id>/snooze/", view.email_snooze, name="email-snooze"),
    path("<str:email_id>/archive/", view.email_archive, name="email-archive"),
    path("<str:email_id>/trash/", view.email_trash, name="email-trash"),
    path("<str:email_id>/spam/", view.email_spam, name="email-spam"),
    path("<str:email_id>/move-to-inbox/", view.email_move_to_inbox, name="email-move-to-inbox"),
    path("<str:email_id>/delete/", view.email_delete, name="email-delete"),
    path("<str:email_id>/thread-reply/<int:reply_index>/", view.email_delete_thread_reply,
         name="email-delete-thread-reply"),
    path("<str:email_id>/sent-reply/<int:reply_index>/", view.email_delete_sent_reply,
         name="email-delete-sent-reply"),
]
