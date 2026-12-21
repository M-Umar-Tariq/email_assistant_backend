from django.apps import AppConfig


class ApiConfig(AppConfig):
    name = "api"
    verbose_name = "Smart Mail AI API"

    def ready(self):
        from api import checks  # noqa: F401  (registers the startup configuration checks)
        from api.controllers.mailboxes.scheduler import start_scheduler
        start_scheduler()
