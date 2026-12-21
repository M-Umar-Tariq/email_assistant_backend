"""ASGI entry point. Also runs one-time startup maintenance for serving processes."""

import os

from django.core.asgi import get_asgi_application

os.environ.setdefault("DJANGO_SETTINGS_MODULE", "email_assistant.settings")

application = get_asgi_application()

from database.db import run_startup_tasks  # noqa: E402  (needs Django settings loaded)

run_startup_tasks()
