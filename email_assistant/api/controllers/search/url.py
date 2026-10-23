"""Routes for semantic email search."""

from django.urls import path
from . import view

urlpatterns = [
    path("", view.search, name="search"),
]
