from django.urls import include, path

urlpatterns = [
    path("administration/", include("api.controllers.administration.urls")),
    path("assistant/", include("api.controllers.assistant.urls")),
    path("authentication/", include("api.controllers.authentication.urls")),
    path("calendar/", include("api.controllers.calendar.urls")),
    path("compose/", include("api.controllers.compose.urls")),
    path("feedback/", include("api.controllers.feedback.urls")),
    path("insights/", include("api.controllers.insights.urls")),
    path("emails/", include("api.controllers.mail.urls")),
    path("mailboxes/", include("api.controllers.mailboxes.urls")),
    path("settings/", include("api.controllers.settings.urls")),
]
