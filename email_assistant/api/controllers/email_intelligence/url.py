"""Routes for AI features about a single email, and the inbox filter."""

from django.urls import path

from . import view

urlpatterns = [
    path("ask/<str:email_id>/", view.ask_about_email, name="ai-ask-about-email"),
    path("instant-replies/<str:email_id>/", view.instant_replies, name="ai-instant-replies"),
    path("thread-summary/<str:email_id>/", view.thread_summary, name="ai-thread-summary"),
    path("inbox-filter/", view.inbox_filter, name="ai-inbox-filter"),
    path("suggested-questions/", view.suggested_questions, name="ai-suggested-questions"),
]
