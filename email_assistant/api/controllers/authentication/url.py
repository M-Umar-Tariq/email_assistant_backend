"""Routes for registration, login and the current user."""

from django.urls import path
from . import view

urlpatterns = [
    path("register/", view.register, name="auth-register"),
    path("login/", view.login, name="auth-login"),
    path("refresh/", view.refresh, name="auth-refresh"),
    path("logout/", view.logout, name="auth-logout"),
    path("me/", view.me, name="auth-me"),
    path("delete-account/", view.delete_account, name="auth-delete-account"),
]
