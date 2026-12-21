"""Startup configuration checks.

Run by Django's check framework, so `manage.py check`, `runserver` and any
management command refuse to start on a misconfigured deployment instead of
failing later on a user's request. Messages name the setting, never its value.
"""

from django.conf import settings
from django.core.checks import Error, Warning, register

# The placeholder shipped in settings.py as a last resort for local work.
INSECURE_SECRET_KEY = "django-insecure-change-this-in-production"

# Settings without which no request can be served. SECRET_KEY is left to Django,
# which refuses to start without it.
REQUIRED = ("JWT_SECRET_KEY", "MONGODB_URI", "MONGODB_DB_NAME", "ENCRYPTION_KEY")

# Settings that only switch a feature off when missing.
OPTIONAL = {
    "OPENAI_API_KEY": "AI replies, summaries and the assistant will be unavailable.",
    "QDRANT_URL": "Semantic search falls back to keyword matching.",
    "COHERE_API_KEY": "Search results will not be reranked.",
}

GOOGLE_SETTINGS = ("GOOGLE_CLIENT_ID", "GOOGLE_CLIENT_SECRET", "GOOGLE_REDIRECT_URI")


def _missing(name: str) -> bool:
    return not str(getattr(settings, name, "") or "").strip()


@register()
def check_required_configuration(app_configs, **kwargs):
    """Every setting the application cannot run without is present and usable."""
    problems = [
        Error(f"{name} is not configured. Set it in the environment or .env file.",
              id=f"api.E001.{name}")
        for name in REQUIRED if _missing(name)
    ]
    if not _missing("ENCRYPTION_KEY") and not _is_valid_fernet_key():
        problems.append(Error(
            "ENCRYPTION_KEY is not a valid Fernet key. Generate one with "
            "`python -c \"from cryptography.fernet import Fernet; print(Fernet.generate_key().decode())\"`.",
            id="api.E002",
        ))
    return problems


def _is_valid_fernet_key() -> bool:
    from cryptography.fernet import Fernet

    try:
        Fernet(settings.ENCRYPTION_KEY.encode())
        return True
    except (ValueError, TypeError):
        return False


@register()
def check_production_configuration(app_configs, **kwargs):
    """Settings that are acceptable locally but unsafe once DEBUG is off."""
    if settings.DEBUG:
        return []
    problems = []
    if settings.SECRET_KEY == INSECURE_SECRET_KEY:
        problems.append(Error("SECRET_KEY still holds the development placeholder.",
                              id="api.E003"))
    if settings.JWT_SECRET_KEY == settings.SECRET_KEY:
        problems.append(Warning("JWT_SECRET_KEY falls back to SECRET_KEY; set a separate key "
                                "so rotating one does not invalidate the other.",
                                id="api.W001"))
    if "*" in settings.ALLOWED_HOSTS:
        problems.append(Error("ALLOWED_HOSTS allows any host. List the real hostnames.",
                              id="api.E004"))
    return problems


@register()
def check_optional_integrations(app_configs, **kwargs):
    """Report, without blocking startup, which features are switched off."""
    problems = [
        Warning(f"{name} is not configured. {consequence}", id=f"api.W002.{name}")
        for name, consequence in OPTIONAL.items() if _missing(name)
    ]
    configured = [name for name in GOOGLE_SETTINGS if not _missing(name)]
    if configured and len(configured) < len(GOOGLE_SETTINGS):
        problems.append(Warning(
            "Google OAuth is only partly configured, so connecting a Gmail account will fail. "
            f"Missing: {', '.join(name for name in GOOGLE_SETTINGS if _missing(name))}.",
            id="api.W003",
        ))
    return problems
