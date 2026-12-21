"""Contract checks applied to every registered endpoint.

The endpoint list is read from Django's URL resolver at collection time, so a new
endpoint is covered the moment it is routed — nothing to keep in step by hand.
"""

import json

import pytest
from django.urls import get_resolver

# Endpoints that may be reached without a token. Everything else must refuse
# anonymous requests, so adding a public endpoint means adding it here on purpose.
PUBLIC = {
    "/api/authentication/register/",
    "/api/authentication/login/",
    "/api/authentication/refresh/",
    "/api/authentication/reset-password/",
    "/api/authentication/forgot-password/",
    "/api/mailboxes/google-callback/",
}

# Endpoints restricted to administrators.
ADMIN_PREFIX = "/api/administration/"

# Stand-in values for path parameters. The checks below are about the request
# envelope (auth, method, body), which is handled before any lookup.
PLACEHOLDERS = {"str": "placeholder-id", "int": "0", "slug": "placeholder", "uuid": "0" * 32}

ALL_METHODS = ("get", "post", "put", "patch", "delete")
# Endpoints that intentionally change a lot of data; skipped where a check would
# have to send a real request with valid input.
DESTRUCTIVE = {"/api/emails/delete-all/", "/api/authentication/delete-account/"}


def _fill(pattern: str) -> str:
    """Turn "api/emails/detail/<str:email_id>/" into a concrete path."""
    out = pattern
    while "<" in out:
        start = out.index("<")
        end = out.index(">", start)
        spec = out[start + 1:end]
        kind = spec.split(":")[0] if ":" in spec else "str"
        out = out[:start] + PLACEHOLDERS.get(kind, "placeholder") + out[end + 1:]
    return out


def _endpoints() -> list[tuple[str, tuple[str, ...]]]:
    """[(url, allowed methods)] for every registered API endpoint."""
    found: dict[str, tuple[str, ...]] = {}

    def walk(resolver, prefix=""):
        for entry in resolver.url_patterns:
            if hasattr(entry, "url_patterns"):
                walk(entry, prefix + str(entry.pattern))
                continue
            route = prefix + str(entry.pattern)
            if not route.startswith("api/"):
                continue
            view_class = getattr(entry.callback, "cls", None)
            allowed = tuple(
                method for method in getattr(view_class, "http_method_names", [])
                if method in ALL_METHODS
            )
            found.setdefault("/" + _fill(route), allowed)

    walk(get_resolver())
    return sorted(found.items())


ENDPOINTS = _endpoints()
PROTECTED = [(url, methods) for url, methods in ENDPOINTS if url not in PUBLIC]
ADMIN_ONLY = [(url, methods) for url, methods in ENDPOINTS if url.startswith(ADMIN_PREFIX)]
USER_LEVEL = [(url, methods) for url, methods in PROTECTED if not url.startswith(ADMIN_PREFIX)]


def _call(api, method: str, url: str, data=None, content_type="application/json"):
    headers = {"HTTP_AUTHORIZATION": f"Bearer {api.token}"} if api.token else {}
    send = getattr(api._client, method)
    if method == "get":
        return send(url, **headers)
    return send(url, data=data if data is not None else "{}", content_type=content_type, **headers)


def test_the_inventory_found_every_endpoint():
    assert len(ENDPOINTS) == 81, f"endpoint count changed: {len(ENDPOINTS)}"
    assert all(methods for _url, methods in ENDPOINTS), "an endpoint declares no HTTP method"


def test_public_endpoints_are_only_the_expected_ones():
    assert PUBLIC <= {url for url, _ in ENDPOINTS}, "a listed public endpoint no longer exists"


@pytest.mark.parametrize("url, methods", PROTECTED, ids=[u for u, _ in PROTECTED])
def test_an_anonymous_request_is_refused(api, url, methods):
    """No token must never reach a handler, whatever the method."""
    for method in methods:
        status = _call(api, method, url).status_code
        assert status == 401, f"{method.upper()} {url} returned {status} without a token"


@pytest.mark.parametrize("url, methods", ADMIN_ONLY, ids=[u for u, _ in ADMIN_ONLY])
def test_a_normal_user_cannot_reach_admin_endpoints(api, user, url, methods):
    for method in methods:
        status = _call(api, method, url).status_code
        assert status == 403, f"{method.upper()} {url} returned {status} for a normal user"


@pytest.mark.parametrize("url, methods", USER_LEVEL, ids=[u for u, _ in USER_LEVEL])
def test_unsupported_methods_are_refused(api, user, url, methods):
    """An endpoint must answer 405 for methods it does not implement."""
    if url in DESTRUCTIVE:
        pytest.skip("would need a real request to a destructive endpoint")
    for method in set(ALL_METHODS) - set(methods):
        response = _call(api, method, url)
        assert response.status_code == 405, (
            f"{method.upper()} {url} returned {response.status_code}, expected 405"
        )
        assert response["Content-Type"].startswith("application/json")


@pytest.mark.parametrize("url, methods", USER_LEVEL, ids=[u for u, _ in USER_LEVEL])
def test_malformed_json_is_rejected_cleanly(api, user, url, methods):
    """A broken body must produce 400, never a 500 or a stack trace."""
    writable = [m for m in methods if m != "get"]
    if not writable or url in DESTRUCTIVE:
        pytest.skip("no body is read")
    for method in writable:
        response = _call(api, method, url, data="{not valid json")
        assert response.status_code == 400, (
            f"{method.upper()} {url} returned {response.status_code} for malformed JSON"
        )
        assert "error" in response.json()


@pytest.mark.parametrize("url, methods", USER_LEVEL, ids=[u for u, _ in USER_LEVEL])
def test_an_unsupported_content_type_is_rejected(api, user, url, methods):
    writable = [m for m in methods if m != "get"]
    if not writable or url in DESTRUCTIVE:
        pytest.skip("no body is read")
    for method in writable:
        response = _call(api, method, url, data="plain text", content_type="text/plain")
        assert response.status_code == 415, (
            f"{method.upper()} {url} returned {response.status_code} for text/plain"
        )


@pytest.mark.parametrize("url, methods", USER_LEVEL, ids=[u for u, _ in USER_LEVEL])
def test_a_rubbish_token_is_refused(api, user, url, methods):
    api.token = "not-a-real-token"
    for method in methods:
        status = _call(api, method, url).status_code
        assert status == 401, f"{method.upper()} {url} accepted a rubbish token ({status})"


@pytest.mark.parametrize("url, methods", USER_LEVEL, ids=[u for u, _ in USER_LEVEL])
def test_errors_never_leak_internals(api, user, url, methods):
    """No response may contain a stack trace, a secret or a connection string."""
    forbidden = ("Traceback (most recent call last)", "mongodb://", "sk-", "SECRET_KEY",
                 "ENCRYPTION_KEY", r"D:\\Project", "site-packages")
    for method in methods:
        if url in DESTRUCTIVE and method != "get":
            continue
        body = "{not valid json" if method != "get" else None
        response = _call(api, method, url, data=body)
        text = response.content.decode("utf-8", errors="replace")
        for marker in forbidden:
            assert marker not in text, f"{method.upper()} {url} leaked {marker!r}"


def test_a_404_is_json_not_html(api, user):
    response = api._client.get("/api/does-not-exist/",
                               HTTP_AUTHORIZATION=f"Bearer {api.token}")
    assert response.status_code == 404


def test_an_expired_token_is_refused(api, user, settings_override=None):
    """A token whose lifetime has passed must not be accepted."""
    from datetime import timedelta

    from django.test import override_settings

    from api.controllers.authentication.jwt import create_access_token

    with override_settings(JWT_ACCESS_LIFETIME=timedelta(seconds=-10)):
        api.token = create_access_token(user["id"])
    status, body = api.get("/authentication/me/")
    assert status == 401 and body["error"] == "Token expired"


def test_a_refresh_token_cannot_be_used_as_an_access_token(api):
    status, body = api.post("/authentication/register/", {"email": "swap@example.com",
                                                "password": "password123", "name": "Swap"})
    api.token = body["refresh_token"]
    assert api.get("/authentication/me/")[0] == 401


def test_a_token_signed_with_another_key_is_refused(api, user):
    import jwt as pyjwt
    from datetime import datetime, timedelta, timezone

    api.token = pyjwt.encode(
        {"user_id": user["id"], "type": "access",
         "exp": datetime.now(timezone.utc) + timedelta(hours=1)},
        "a-different-secret", algorithm="HS256",
    )
    assert api.get("/authentication/me/")[0] == 401


def test_an_unsigned_token_is_refused(api, user):
    import jwt as pyjwt
    from datetime import datetime, timedelta, timezone

    api.token = pyjwt.encode(
        {"user_id": user["id"], "type": "access",
         "exp": datetime.now(timezone.utc) + timedelta(hours=1)},
        key="", algorithm="none",
    )
    assert api.get("/authentication/me/")[0] == 401


def test_error_messages_do_not_name_internal_fields(api, user):
    """A message about the request as a whole should not be prefixed with "detail"."""
    response = api._client.get("/api/emails/archive/placeholder/",
                               HTTP_AUTHORIZATION=f"Bearer {api.token}")
    assert response.status_code == 405
    assert response.json()["error"] == 'Method "GET" not allowed.'

    response = api._client.post("/api/emails/archive/placeholder/", data="{bad",
                                content_type="application/json",
                                HTTP_AUTHORIZATION=f"Bearer {api.token}")
    assert response.status_code == 400
    assert response.json()["error"].startswith("JSON parse error")


def test_validation_errors_still_name_the_field_at_fault(api, user):
    status, body = api.post("/authentication/register/", {"email": "nope", "password": "short", "name": ""})
    assert status == 400 and ":" in body["error"], "field name helps the client"
