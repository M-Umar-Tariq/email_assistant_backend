"""Routes for product feedback."""

from django.urls import path

from . import view

urlpatterns = [
    path("", view.feedback_submit, name="feedback-submit"),
]
