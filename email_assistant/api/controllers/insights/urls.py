
from django.urls import path
from . import view

urlpatterns = [
    # Daily Briefing
    path("briefing/", view.briefing, name="briefing"),
    path("ai-briefing/", view.ai_briefing, name="ai-briefing"),

    # Email Analytics
    path("overview/", view.overview, name="analytics-overview"),
    path("volume/", view.volume, name="analytics-volume"),
    path("senders/", view.top_senders, name="analytics-top-senders"),
    path("categories/", view.categories, name="analytics-categories"),
    path("metrics/", view.metrics, name="analytics-metrics"),
]
