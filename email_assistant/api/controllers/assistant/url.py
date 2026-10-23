"""Routes for the conversational assistant."""

from django.urls import path

from . import view

urlpatterns = [
    path("ai/ask/", view.ask, name="ai-ask"),
    path("agent/chat/", view.chat, name="agent-chat"),
    path("agent/suggestions/", view.suggestions, name="agent-suggestions"),
]
