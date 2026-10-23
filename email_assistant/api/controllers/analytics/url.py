"""Routes for mailbox analytics."""

from django.urls import path
from . import view

urlpatterns = [
    path("overview/", view.overview, name="analytics-overview"),
    path("volume/", view.volume, name="analytics-volume"),
    path("top-senders/", view.top_senders, name="analytics-top-senders"),
    path("categories/", view.categories, name="analytics-categories"),
    path("metrics/", view.metrics, name="analytics-metrics"),
]
