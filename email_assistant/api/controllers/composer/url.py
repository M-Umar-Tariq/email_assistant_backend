"""Routes for the writing helpers (draft, rewrite, proofread, contacts)."""

from django.urls import path
from . import view

urlpatterns = [
    path("generate/", view.generate, name="compose-generate"),
    path("rewrite/", view.rewrite, name="compose-rewrite"),
    path("proofread/", view.proofread, name="compose-proofread"),
    path("contact/", view.contact_intelligence, name="compose-contact"),
]
