from django.urls import path
from . import view

urlpatterns = [
    path("view/", view.settings_view, name="settings-view"),
    path("relabel/", view.relabel_emails, name="settings-relabel"),
]
