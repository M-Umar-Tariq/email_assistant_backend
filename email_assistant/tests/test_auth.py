"""Registration, login, tokens and account deletion."""

import pytest

from database.db import refresh_tokens_col, user_settings_col


def register(api, **overrides):
    payload = {"email": "new@example.com", "password": "password123", "name": "New User", **overrides}
    return api.post("/authentication/register/", payload)


class TestRegistration:
    def test_registering_returns_the_user_and_tokens(self, api):
        status, body = register(api)

        assert status == 201
        assert body["user"]["email"] == "new@example.com"
        assert body["user"]["is_admin"] is False
        assert body["access_token"] and body["refresh_token"]

    def test_registration_creates_default_settings(self, api):
        status, body = register(api)
        stored = user_settings_col().find_one({"user_id": body["user"]["id"]})
        assert stored and stored["auto_labeling"] is True

    def test_the_email_address_is_stored_lowercase(self, api):
        status, body = register(api, email="MiXeD@Example.COM")
        assert body["user"]["email"] == "mixed@example.com"

    def test_the_same_address_cannot_register_twice(self, api):
        register(api)
        status, body = register(api, name="Impostor")
        assert status == 409 and "already exists" in body["error"]

    def test_registering_again_differing_only_in_case_is_refused(self, api):
        register(api, email="person@example.com")
        assert register(api, email="PERSON@example.com")[0] == 409

    @pytest.mark.parametrize("payload, field", [
        ({"password": "short"}, "password"),
        ({"email": "not-an-email"}, "email"),
        ({"email": ""}, "email"),
        ({"name": ""}, "name"),
    ])
    def test_invalid_details_are_rejected(self, api, payload, field):
        status, body = register(api, **payload)
        assert status == 400 and field in body["error"]


class TestLogin:
    def test_login_succeeds_whatever_the_capitalisation(self, api):
        register(api, email="person@example.com")
        status, body = api.post("/authentication/login/", {"email": "PERSON@EXAMPLE.COM", "password": "password123"})
        assert status == 200 and body["access_token"]

    def test_the_wrong_password_is_refused_without_saying_why(self, api):
        register(api)
        status, body = api.post("/authentication/login/", {"email": "new@example.com", "password": "wrong"})
        assert status == 401 and body["error"] == "Invalid email or password"

    def test_an_unknown_address_gives_the_same_message(self, api):
        status, body = api.post("/authentication/login/", {"email": "nobody@example.com", "password": "password123"})
        assert status == 401 and body["error"] == "Invalid email or password"

    def test_a_disabled_account_cannot_log_in(self, api):
        status, body = register(api)
        from bson import ObjectId

        from database.db import users_col
        users_col().update_one({"_id": ObjectId(body["user"]["id"])}, {"$set": {"disabled": True}})

        status, body = api.post("/authentication/login/", {"email": "new@example.com", "password": "password123"})
        assert status == 401 and body["error"] == "Account disabled"


class TestTokens:
    def test_the_access_token_grants_access(self, api, user):
        status, body = api.get("/authentication/me/")
        assert status == 200 and body["email"] == "user@example.com"

    @pytest.mark.parametrize("header", ["", "Bearer", "Bearer nonsense", "Basic abc"])
    def test_a_malformed_token_is_refused(self, api, user, header):
        api.token = header.replace("Bearer ", "") if header.startswith("Bearer ") else None
        status, body = api.get("/authentication/me/")
        assert status == 401 and "error" in body

    def test_a_refresh_token_can_be_used_once(self, api):
        status, body = register(api)
        refresh = body["refresh_token"]

        status, first = api.post("/authentication/refresh/", {"refresh_token": refresh})
        assert status == 200 and first["access_token"]

        status, second = api.post("/authentication/refresh/", {"refresh_token": refresh})
        assert status == 401, "a refresh token must not be reusable"

    def test_consecutive_tokens_are_distinct(self, api):
        status, body = register(api)
        first = api.post("/authentication/refresh/", {"refresh_token": body["refresh_token"]})[1]
        second = api.post("/authentication/refresh/", {"refresh_token": first["refresh_token"]})[1]
        assert first["access_token"] != second["access_token"]

    def test_refresh_requires_a_token(self, api):
        assert api.post("/authentication/refresh/", {})[0] == 400

    def test_an_access_token_cannot_be_used_to_refresh(self, api):
        status, body = register(api)
        assert api.post("/authentication/refresh/", {"refresh_token": body["access_token"]})[0] == 401

    def test_logging_out_invalidates_the_refresh_token(self, api):
        status, body = register(api)
        api.token = body["access_token"]

        api.post("/authentication/logout/", {"refresh_token": body["refresh_token"]})

        assert api.post("/authentication/refresh/", {"refresh_token": body["refresh_token"]})[0] == 401
        assert refresh_tokens_col().count_documents({"token": body["refresh_token"]}) == 0


class TestProfile:
    def test_the_name_and_timezone_can_be_changed(self, api, user):
        status, body = api.patch("/authentication/me/", {"name": "Renamed", "timezone": "Asia/Karachi"})
        assert status == 200 and body["name"] == "Renamed" and body["timezone"] == "Asia/Karachi"

    def test_an_unknown_timezone_is_rejected(self, api, user):
        status, body = api.patch("/authentication/me/", {"timezone": "Mars/Olympus"})
        assert status == 400 and "timezone" in body["error"]


class TestAccountDeletion:
    def test_deleting_the_account_removes_everything_and_the_token_stops_working(
            self, api, mailbox, inbox, synced, user):
        inbox("<a@x>")
        synced()

        status, _ = api.post("/authentication/delete-account/")
        assert status == 204

        from database.db import email_bodies_col, email_metadata_col, mailboxes_col
        for collection in (email_metadata_col, email_bodies_col, mailboxes_col, user_settings_col):
            assert collection().count_documents({"user_id": user["id"]}) == 0, collection.__name__
        assert api.get("/authentication/me/")[0] == 401


class TestResetPassword:
    @staticmethod
    def _capture_reset_code(monkeypatch):
        captured = {}

        def fake_send(**kwargs):
            import re

            match = re.search(r"Your verification code: (\d{6})", kwargs["text_body"])
            captured["code"] = match.group(1)

        monkeypatch.setattr(
            "api.controllers.authentication.services.send_system_email",
            fake_send,
        )
        return captured

    def test_reset_password_updates_credentials(self, api, monkeypatch):
        captured = self._capture_reset_code(monkeypatch)
        register(api, email="reset@example.com", first_name="John", last_name="Doe")
        status, _ = api.post("/authentication/forgot-password/", {
            "email": "reset@example.com",
        })
        assert status == 200
        assert len(captured["code"]) == 6

        status, body = api.post("/authentication/reset-password/", {
            "email": "reset@example.com",
            "code": captured["code"],
            "new_password": "newpassword123",
        })
        assert status == 200
        assert "message" in body

        status, _ = api.post("/authentication/login/", {
            "email": "reset@example.com",
            "password": "password123",
        })
        assert status == 401

        status, login_body = api.post("/authentication/login/", {
            "email": "reset@example.com",
            "password": "newpassword123",
        })
        assert status == 200
        assert login_body["user"]["name"] == "John Doe"

    def test_reset_password_unknown_email_returns_404(self, api, monkeypatch):
        self._capture_reset_code(monkeypatch)
        status, body = api.post("/authentication/forgot-password/", {
            "email": "unknown@example.com",
        })
        assert status == 404
        assert "No account found" in body["error"]

    def test_reset_password_rejects_wrong_code(self, api, monkeypatch):
        self._capture_reset_code(monkeypatch)
        register(api, email="badcode@example.com")
        api.post("/authentication/forgot-password/", {"email": "badcode@example.com"})
        status, body = api.post("/authentication/reset-password/", {
            "email": "badcode@example.com",
            "code": "000000",
            "new_password": "newpassword123",
        })
        assert status == 400
        assert "Invalid" in body["error"]

