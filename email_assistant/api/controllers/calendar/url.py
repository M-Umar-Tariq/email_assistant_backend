"""Routes for calendar meetings."""

from django.urls import path

from . import view

urlpatterns = [
    path("", view.meeting_list_create, name="calendar-list-create"),
    path("<str:meeting_id>/", view.meeting_detail, name="calendar-detail"),
]
