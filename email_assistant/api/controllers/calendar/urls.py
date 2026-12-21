
from django.urls import path
from . import view

urlpatterns = [
    # Calendar Meetings
    path("meetings/", view.meeting_list_create, name="calendar-list-create"),
    path("meeting/<str:meeting_id>/", view.meeting_detail, name="calendar-detail"),

    # Email Meeting Intelligence
    path("emails/", view.emails_with_meetings, name="calendar-emails"),
    path("add/<str:email_id>/", view.add_meeting, name="calendar-add"),
    path("dismiss/<str:email_id>/", view.dismiss_meeting, name="calendar-dismiss"),
]
