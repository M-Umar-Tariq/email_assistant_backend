from django.http import JsonResponse
from django.urls import include, path


def health(request):
    return JsonResponse({"service": "Smart Mail AI API", "status": "ok"})


urlpatterns = [
    path("", health),
    path("api/", include("api.urls")),
]
