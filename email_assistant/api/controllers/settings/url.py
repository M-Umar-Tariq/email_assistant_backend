"""Routes for user settings and re-labelling."""

from django.urls import path
from . import view

urlpatterns = [
    path("", view.settings_view, name="settings"),
    path("relabel/", view.relabel_emails, name="settings-relabel"),
]
