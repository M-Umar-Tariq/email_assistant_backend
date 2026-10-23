"""Routes for approving or rejecting assistant actions."""

from django.urls import path

from . import view

urlpatterns = [
    path("execute/", view.execute, name="agent-execute"),
    path("reject/<str:action_id>/", view.reject, name="agent-reject"),
]
