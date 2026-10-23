"""Routes for the learned user profile."""

from django.urls import path

from . import view

urlpatterns = [
    path("profile/", view.profile, name="agent-profile"),
    path("profile/build/", view.build_profile, name="agent-profile-build"),
]
