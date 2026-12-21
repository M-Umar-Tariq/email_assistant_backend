from django.urls import path
from . import view

urlpatterns = [
    path("submit/", view.feedback_submit, name="feedback-submit"),
]
