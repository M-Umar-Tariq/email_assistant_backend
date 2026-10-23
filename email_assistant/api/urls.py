"""Where each controller is mounted.

Several controllers share a prefix: everything about email lives under /api/emails/,
split by what it does (browsing, organising, sending, meeting suggestions). Django
tries each include in order, so the routes stay exactly where the clients expect them.
"""

from django.urls import include, path

urlpatterns = [
    path("auth/", include("api.controllers.authentication.url")),
    path("admin/", include("api.controllers.administration.url")),

    path("mailboxes/", include("api.controllers.mailboxes.url")),

    # Email, by responsibility. Fixed paths come before "<email_id>/" patterns.
    path("emails/", include("api.controllers.email_actions.url")),
    path("emails/", include("api.controllers.outbox.url")),
    path("emails/", include("api.controllers.meeting_suggestions.url")),
    path("emails/", include("api.controllers.inbox.url")),

    path("briefing/", include("api.controllers.daily_briefing.url")),
    path("analytics/", include("api.controllers.analytics.url")),
    path("calendar/", include("api.controllers.calendar.url")),
    path("search/", include("api.controllers.search.url")),

    # The assistant owns both /ai/ask/ and /agent/chat/, so it is mounted at the root.
    path("", include("api.controllers.assistant.url")),
    path("ai/", include("api.controllers.email_intelligence.url")),
    path("agent/", include("api.controllers.assistant_actions.url")),
    path("agent/", include("api.controllers.user_profile.url")),

    path("compose/", include("api.controllers.composer.url")),
    path("settings/", include("api.controllers.settings.url")),
    path("feedback/", include("api.controllers.feedback.url")),
]
