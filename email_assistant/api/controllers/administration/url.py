"""Routes for the admin dashboard."""

from django.urls import path
from . import view

urlpatterns = [
    path("stats/", view.stats, name="admin-stats"),
    path("activity/", view.recent_activity, name="admin-activity"),
    path("feedback/", view.feedback_list, name="admin-feedback-list"),
    path("mailboxes/", view.mailboxes_list, name="admin-mailboxes"),
    path("users/", view.users_list, name="admin-users-list"),
    path("users/<str:user_id>/", view.user_detail, name="admin-user-detail"),
]
