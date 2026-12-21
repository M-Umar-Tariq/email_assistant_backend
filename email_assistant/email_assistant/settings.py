"""
Django settings for the Smart Mail AI backend.

All application data lives in MongoDB and is accessed through PyMongo
(see `database/db.py`). Django is only used for routing, request parsing
and responses, so no SQL database is configured.
"""

import os
from datetime import timedelta
from pathlib import Path

from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent.parent

load_dotenv(BASE_DIR / ".env")


def _env_list(name: str, default: str = "") -> list[str]:
    return [item.strip() for item in os.getenv(name, default).split(",") if item.strip()]


SECRET_KEY = os.getenv("SECRET_KEY", "django-insecure-change-this-in-production")
DEBUG = os.getenv("DEBUG", "True").lower() in ("true", "1", "yes")
ALLOWED_HOSTS = _env_list("ALLOWED_HOSTS", "localhost,127.0.0.1")

INSTALLED_APPS = [
    "django.contrib.contenttypes",
    "django.contrib.auth",
    "django.contrib.staticfiles",
    "rest_framework",
    "corsheaders",
    "api.apps.ApiConfig",
]

MIDDLEWARE = [
    "django.middleware.security.SecurityMiddleware",
    "corsheaders.middleware.CorsMiddleware",
    "django.middleware.common.CommonMiddleware",
    "django.middleware.clickjacking.XFrameOptionsMiddleware",
]

ROOT_URLCONF = "email_assistant.urls"
WSGI_APPLICATION = "email_assistant.wsgi.application"

# No SQL database: every collection is accessed with PyMongo.
DATABASES = {}

LANGUAGE_CODE = "en-us"
TIME_ZONE = "UTC"
USE_I18N = True
USE_TZ = True

STATIC_URL = "static/"
STATIC_ROOT = BASE_DIR / "staticfiles"

# ---------------------------------------------------------------------------
# CORS
# ---------------------------------------------------------------------------
CORS_ALLOWED_ORIGINS = _env_list("CORS_ALLOWED_ORIGINS", "http://localhost:3000")
CORS_ALLOW_CREDENTIALS = True
CSRF_TRUSTED_ORIGINS = _env_list("CSRF_TRUSTED_ORIGINS")

# ---------------------------------------------------------------------------
# Django REST Framework (JWT auth is handled by api.controllers.authentication.jwt decorators)
# ---------------------------------------------------------------------------
REST_FRAMEWORK = {
    "DEFAULT_RENDERER_CLASSES": ["rest_framework.renderers.JSONRenderer"],
    "DEFAULT_PARSER_CLASSES": ["rest_framework.parsers.JSONParser"],
    "DEFAULT_AUTHENTICATION_CLASSES": [],
    "DEFAULT_PERMISSION_CLASSES": [],
    "UNAUTHENTICATED_USER": None,
    "EXCEPTION_HANDLER": "api.exceptions.exception_handler",
}

# ---------------------------------------------------------------------------
# MongoDB
# ---------------------------------------------------------------------------
MONGODB_URI = os.getenv("MONGODB_URI", "mongodb://localhost:27017")
MONGODB_DB_NAME = os.getenv("MONGODB_DB_NAME", "email_assistant")

# ---------------------------------------------------------------------------
# Qdrant (vector search only — email content lives in MongoDB)
# ---------------------------------------------------------------------------
QDRANT_URL = os.getenv("QDRANT_URL", "")
QDRANT_API_KEY = os.getenv("QDRANT_API_KEY", "") or None
QDRANT_COLLECTION_EMAIL_CHUNKS = os.getenv("QDRANT_COLLECTION_EMAIL_CHUNKS", "emails")
QDRANT_TIMEOUT = int(os.getenv("QDRANT_TIMEOUT", "10"))

# ---------------------------------------------------------------------------
# OpenAI
# ---------------------------------------------------------------------------
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")
OPENAI_EMBEDDING_MODEL = os.getenv("OPENAI_EMBEDDING_MODEL", "text-embedding-3-small")
OPENAI_CHAT_MODEL = os.getenv("OPENAI_CHAT_MODEL", "gpt-4o-mini")
OPENAI_FAST_MODEL = os.getenv("OPENAI_FAST_MODEL", "gpt-4o-mini")
OPENAI_FLAGSHIP_MODEL = os.getenv("OPENAI_FLAGSHIP_MODEL", "gpt-4o")

# ---------------------------------------------------------------------------
# Cohere (reranking)
# ---------------------------------------------------------------------------
COHERE_API_KEY = os.getenv("COHERE_API_KEY", "")
COHERE_RERANK_MODEL = os.getenv("COHERE_RERANK_MODEL", "rerank-multilingual-v3.0")

# ---------------------------------------------------------------------------
# JWT
# ---------------------------------------------------------------------------
JWT_SECRET_KEY = os.getenv("JWT_SECRET_KEY", SECRET_KEY)
JWT_ACCESS_LIFETIME = timedelta(minutes=int(os.getenv("JWT_ACCESS_LIFETIME_MINUTES", "60")))
JWT_REFRESH_LIFETIME = timedelta(days=int(os.getenv("JWT_REFRESH_LIFETIME_DAYS", "7")))

# Comma-separated emails that always have admin API access (case-insensitive).
ADMIN_EMAILS = frozenset(email.lower() for email in _env_list("ADMIN_EMAILS"))

# ---------------------------------------------------------------------------
# Encryption (Fernet key for stored IMAP/SMTP passwords and OAuth tokens)
# ---------------------------------------------------------------------------
ENCRYPTION_KEY = os.getenv("ENCRYPTION_KEY", "")

# ---------------------------------------------------------------------------
# Google OAuth (Gmail connect)
# ---------------------------------------------------------------------------
GOOGLE_CLIENT_ID = os.getenv("GOOGLE_CLIENT_ID", "")
GOOGLE_CLIENT_SECRET = os.getenv("GOOGLE_CLIENT_SECRET", "")
GOOGLE_REDIRECT_URI = os.getenv("GOOGLE_REDIRECT_URI", "")
GOOGLE_OAUTH_SCOPES = os.getenv("GOOGLE_OAUTH_SCOPES", "openid email profile https://mail.google.com/")
FRONTEND_APP_URL = os.getenv("FRONTEND_APP_URL", "http://localhost:3000")

# ---------------------------------------------------------------------------
# Chunking (for embeddings)
# ---------------------------------------------------------------------------
CHUNK_SIZE_TOKENS = int(os.getenv("CHUNK_SIZE_TOKENS", "512"))
CHUNK_OVERLAP_TOKENS = int(os.getenv("CHUNK_OVERLAP_TOKENS", "50"))

# ---------------------------------------------------------------------------
# System email (password reset and other transactional mail)
# ---------------------------------------------------------------------------
SYSTEM_SMTP_HOST = os.getenv("SYSTEM_SMTP_HOST", "")
SYSTEM_SMTP_PORT = int(os.getenv("SYSTEM_SMTP_PORT", "587"))
SYSTEM_SMTP_USER = os.getenv("SYSTEM_SMTP_USER", "")
SYSTEM_SMTP_PASSWORD = os.getenv("SYSTEM_SMTP_PASSWORD", "")
SYSTEM_SMTP_USE_TLS = os.getenv("SYSTEM_SMTP_USE_TLS", "true").lower() in (
    "true",
    "1",
    "yes",
)
SYSTEM_EMAIL_FROM = os.getenv("SYSTEM_EMAIL_FROM", "")
SYSTEM_EMAIL_FROM_NAME = os.getenv("SYSTEM_EMAIL_FROM_NAME", "Smart Mail AI")
