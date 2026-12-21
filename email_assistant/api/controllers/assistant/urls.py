
from django.urls import path
from . import view

urlpatterns = [
    # Main AI Assistant
    path("ask/", view.ask, name="assistant-ask"),
    path("stream/", view.ask_stream, name="assistant-stream"),
    path("chat/", view.chat, name="assistant-chat"),
    path("suggestions/", view.suggestions, name="assistant-suggestions"),

    # Email Intelligence
    path("email/<str:email_id>/", view.ask_about_email, name="assistant-email"),
    path("replies/<str:email_id>/", view.instant_replies, name="assistant-replies"),
    path("summary/<str:email_id>/", view.thread_summary, name="assistant-summary"),
    path("questions/", view.suggested_questions, name="assistant-questions"),
    path("followups/", view.follow_ups, name="assistant-followups"),

    # Agent Actions
    path("execute/", view.execute, name="assistant-execute"),
    path("reject/<str:action_id>/", view.reject, name="assistant-reject"),

    # AI User Profile
    path("profile/", view.profile, name="assistant-profile"),
    path("buildprofile/", view.build_profile, name="assistant-buildprofile"),
]
