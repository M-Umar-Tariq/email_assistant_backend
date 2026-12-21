
from django.urls import path
from . import view

urlpatterns = [
    # Email Generation
    path("generate/", view.generate, name="compose-generate"),
    path("stream/", view.generate_stream, name="compose-generate-stream"),

    # Email Rewriting
    path("rewrite/", view.rewrite, name="compose-rewrite"),
    path("rewritestream/", view.rewrite_stream, name="compose-rewrite-stream"),

    # Contact Intelligence
    path("contact/", view.contact_intelligence, name="compose-contact"),
]
