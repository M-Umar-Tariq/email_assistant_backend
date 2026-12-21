"""Test setup: Django with dummy settings, and every external service replaced by a fake.

No network, no MongoDB and no Qdrant server are needed, and the real `.env` is never read.
"""

import os
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

BACKEND_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BACKEND_ROOT))

from cryptography.fernet import Fernet  # noqa: E402

# Must be set before Django reads settings; `load_dotenv` will not override these.
os.environ.update({
    "DJANGO_SETTINGS_MODULE": "email_assistant.settings",
    "SECRET_KEY": "test-secret-key-for-tests-only",
    "DEBUG": "False",
    "ALLOWED_HOSTS": "testserver,localhost",
    "CORS_ALLOWED_ORIGINS": "http://localhost:3000",
    "MONGODB_URI": "mongodb://unused-in-tests:27017",
    "MONGODB_DB_NAME": "smart_mail_ai_test",
    "QDRANT_URL": "http://unused-in-tests:6333",
    "QDRANT_API_KEY": "",
    "OPENAI_API_KEY": "test-openai-key",
    "OPENAI_FAST_MODEL": "gpt-4o-mini",
    "OPENAI_FLAGSHIP_MODEL": "gpt-4o",
    "COHERE_API_KEY": "test-cohere-key",
    "JWT_SECRET_KEY": "test-jwt-secret-key-at-least-32-bytes-long",
    "JWT_ACCESS_LIFETIME_MINUTES": "60",
    "ENCRYPTION_KEY": Fernet.generate_key().decode(),
    "ADMIN_EMAILS": "admin@example.com",
    "GOOGLE_CLIENT_ID": "",
    "GOOGLE_CLIENT_SECRET": "",
    "GOOGLE_REDIRECT_URI": "",
    "FRONTEND_APP_URL": "http://localhost:3000",
})

import django  # noqa: E402

django.setup()

from django.conf import settings  # noqa: E402

import mongomock  # noqa: E402
from qdrant_client import QdrantClient  # noqa: E402

import api.controllers.mailboxes.imap as imap_module  # noqa: E402
import api.controllers.mailboxes.smtp as smtp_module  # noqa: E402
import api.controllers.mail.background as background  # noqa: E402
import api.controllers.assistant.embedding as embedding_module  # noqa: E402
import api.controllers.assistant.llm as llm_module  # noqa: E402
import api.controllers.assistant.rerank as rerank_module  # noqa: E402
import database.db as db  # noqa: E402

from .fakes import (  # noqa: E402
    FakeCohere,
    FakeImapServer,
    FakeIMAPClient,
    FakeOpenAI,
    FakeSMTP,
    FakeSMTPRegistry,
    make_message,
)

MAILBOX_PASSWORD = "app-password"


def _patch_mongomock_bulk_write() -> None:
    """mongomock does not accept the `sort` argument pymongo 4.18 puts on UpdateOne.

    Real MongoDB handles it; this only teaches the in-memory fake to ignore it.
    """
    from mongomock.collection import BulkOperationBuilder

    original = BulkOperationBuilder.add_update
    if getattr(original, "_accepts_sort", False):
        return

    def add_update(self, *args, sort=None, **kwargs):
        return original(self, *args, **kwargs)

    add_update._accepts_sort = True
    BulkOperationBuilder.add_update = add_update


class _InlineExecutor:
    """Runs background work immediately so tests observe its effects."""

    def submit(self, fn, *args, **kwargs):
        fn(*args, **kwargs)


@pytest.fixture(scope="session", autouse=True)
def _wire_fakes():
    """Point the singleton clients at in-memory fakes, once per test session."""
    mongo = mongomock.MongoClient(tz_aware=True)
    qdrant = QdrantClient(":memory:")

    db._mongo_client = lambda: mongo
    db.get_qdrant = lambda: qdrant
    # Modules that imported `get_qdrant` by name need the fake too.
    import api.controllers.administration.services as admin_services
    import api.controllers.assistant.vector_store as vector_store

    vector_store.get_qdrant = lambda: qdrant
    admin_services.get_qdrant = lambda: qdrant

    _patch_mongomock_bulk_write()
    background._executor = _InlineExecutor()
    imap_module.IMAPClient = FakeIMAPClient
    smtp_module.smtplib.SMTP = FakeSMTP
    smtp_module.smtplib.SMTP_SSL = FakeSMTP

    db.ensure_qdrant_collection()
    db.ensure_indexes()
    yield
    qdrant.close()


@pytest.fixture(scope="session", autouse=True)
def _fast_password_hashers():
    """PBKDF2 on every test registration dominates runtime; MD5 is test-only."""
    from django.test import override_settings

    with override_settings(
        PASSWORD_HASHERS=["django.contrib.auth.hashers.MD5PasswordHasher"],
    ):
        yield


@pytest.fixture
def openai(monkeypatch):
    client = FakeOpenAI()
    monkeypatch.setattr(llm_module, "openai_client", lambda: client)
    monkeypatch.setattr(embedding_module, "openai_client", lambda: client)
    return client


@pytest.fixture
def cohere(monkeypatch):
    client = FakeCohere()
    monkeypatch.setattr(rerank_module, "_client", lambda: client)
    return client


@pytest.fixture
def imap_server():
    server = FakeImapServer()
    FakeIMAPClient.server = server
    return server


@pytest.fixture
def smtp():
    registry = FakeSMTPRegistry()
    FakeSMTP.registry = registry
    return registry


@pytest.fixture(autouse=True)
def clean_state(_wire_fakes, openai, cohere, imap_server, smtp):
    """Start every test with empty collections and an empty vector store."""
    database = db.get_db()
    for name in database.list_collection_names():
        database[name].delete_many({})

    qdrant = db.get_qdrant()
    collection = settings.QDRANT_COLLECTION_EMAIL_CHUNKS
    if qdrant.collection_exists(collection):
        qdrant.delete_collection(collection)
    db.ensure_qdrant_collection()
    yield


# ── Helpers available to every test ──────────────────────────────────────────

@pytest.fixture
def client():
    from django.test import Client

    return Client()


class ApiResponseWrapper(dict):
    """Wrapper that exposes both ResponseHelper metadata and direct result properties."""
    def __getitem__(self, item):
        if super().__contains__(item):
            return super().__getitem__(item)
        res = super().get("result")
        if isinstance(res, dict) and item in res:
            return res[item]
        if isinstance(res, list) and isinstance(item, int):
            return res[item]
        raise KeyError(item)

    def get(self, item, default=None):
        if super().__contains__(item):
            return super().get(item, default)
        res = super().get("result")
        if isinstance(res, dict) and item in res:
            return res[item]
        return default

    def __contains__(self, item):
        if super().__contains__(item):
            return True
        res = self.get("result")
        if isinstance(res, dict):
            return item in res
        return False

    def __iter__(self):
        res = self.get("result")
        if isinstance(res, list):
            return iter(res)
        return super().__iter__()

    def __len__(self):
        res = self.get("result")
        if isinstance(res, list):
            return len(res)
        return super().__len__()

    def __eq__(self, other):
        if super().__eq__(other):
            return True
        res = self.get("result")
        return res == other


class ApiClient:
    """Thin wrapper that keeps the access token and returns (status, body)."""

    def __init__(self, client):
        self._client = client
        self.token: str | None = None

    def request(self, method: str, path: str, data=None, **query):
        headers = {"HTTP_AUTHORIZATION": f"Bearer {self.token}"} if self.token else {}
        url = f"/api{path}"
        if method == "GET":
            response = self._client.get(url, query or None, **headers)
        else:
            import json

            response = getattr(self._client, method.lower())(
                # An empty string, not None: Django's test client would send b"None".
                url, data=json.dumps(data) if data is not None else "",
                content_type="application/json", **headers,
            )
        body = None
        content_type = response.get("Content-Type", "")
        if getattr(response, "streaming", False):
            body = b"".join(response.streaming_content).decode("utf-8")
        elif response.content and content_type.startswith("application/json"):
            raw_json = response.json()
            if isinstance(raw_json, dict) and "response_code" in raw_json and "result" in raw_json:
                body = ApiResponseWrapper(raw_json)
            else:
                body = raw_json
        return response.status_code, body

    def get(self, path, **query):
        return self.request("GET", path, None, **query)

    def post(self, path, data=None):
        return self.request("POST", path, data if data is not None else {})

    def patch(self, path, data=None):
        return self.request("PATCH", path, data or {})

    def delete(self, path):
        return self.request("DELETE", path)

    def login(
        self,
        email="user@example.com",
        password="password123",
        name="Test User",
    ):
        self.token = None

        status, body = self.post(
            "/authentication/register/",
            {
                "email": email,
                "password": password,
                "name": name,
            },
        )

        if status != 201:
            status, body = self.post(
                "/authentication/login/",
                {
                    "email": email,
                    "password": password,
                },
            )

        assert status in (200, 201), (
            f"Authentication failed: HTTP {status}, body={body!r}"
        )
        assert isinstance(body, dict), (
            f"Authentication did not return a JSON object: {body!r}"
        )
        assert "access_token" in body, (
            f"Authentication response missing access_token: {body!r}"
        )
        assert "user" in body, (
            f"Authentication response missing user: {body!r}"
        )

        self.token = body["access_token"]
        return body["user"]


@pytest.fixture
def api(client):
    return ApiClient(client)


@pytest.fixture
def user(api):
    return api.login()


@pytest.fixture
def mailbox(api, user):
    """A connected IMAP mailbox (credentials verified against the fake server)."""
    status, body = api.post("/mailboxes/list/", {
        "name": "Work",
        "email": "me@example.com",
        "username": "me@example.com",
        "password": MAILBOX_PASSWORD,
        "imap_host": "imap.example.com",
        "imap_port": 993,
        "smtp_host": "smtp.example.com",
        "smtp_port": 587,
    })
    assert status == 201, body
    return body


@pytest.fixture
def now():
    return datetime.now(timezone.utc)


@pytest.fixture
def inbox(imap_server, now):
    """Deliver messages to the fake INBOX. Returns the helper used to build them."""

    def deliver(message_id, sender="Alice <alice@example.com>", subject="Hello", body="Hi there",
                minutes_ago=5, folder="INBOX", flags=(), **kwargs):
        raw = make_message(message_id, sender, subject, body, now - timedelta(minutes=minutes_ago), **kwargs)
        return imap_server.deliver(raw, folder, flags)

    return deliver


@pytest.fixture
def synced(api, mailbox, inbox):
    """Sync whatever has been delivered to the fake INBOX."""

    def run(initial_sync="all", limit=None):
        payload = {"initial_sync": initial_sync}

        if limit:
            payload["limit"] = limit

        status, body = api.post(
            f"/mailboxes/sync/{mailbox['id']}/",
            payload,
        )

        assert status == 200, body
        return body

    return run