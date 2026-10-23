"""Routes for the dashboard briefing."""

from django.urls import path
from . import view

urlpatterns = [
    path("", view.briefing, name="briefing"),
    path("ai/", view.ai_briefing, name="ai-briefing"),
]
