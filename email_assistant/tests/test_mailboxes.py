"""Connecting, listing, editing and removing mailboxes."""

import pytest

from api.controllers.mailboxes.encryption import decrypt
from database.db import email_bodies_col, email_metadata_col, mailboxes_col, meetings_col

from .conftest import MAILBOX_PASSWORD

CONNECT = {
    "name": "Work",
    "email": "me@example.com",
    "username": "me@example.com",
    "password": MAILBOX_PASSWORD,
    "imap_host": "imap.example.com",
    "imap_port": 993,
    "smtp_host": "smtp.example.com",
    "smtp_port": 587,
}


class TestConnecting:
    def test_credentials_are_verified_before_the_mailbox_is_saved(self, api, user, imap_server):
        status, body = api.post("/mailboxes/list/", {**CONNECT, "password": "wrong-password"})

        assert status == 400 and "App Password" in body["error"]
        assert mailboxes_col().count_documents({}) == 0, "a mailbox that cannot log in must not be stored"

    def test_connecting_stores_the_mailbox_with_an_encrypted_password(self, api, user):
        status, body = api.post("/mailboxes/list/", CONNECT)

        assert status == 201 and body["sync_status"] == "pending"
        stored = mailboxes_col().find_one({})
        assert stored["encrypted_password"] != MAILBOX_PASSWORD
        assert decrypt(stored["encrypted_password"]) == MAILBOX_PASSWORD

    def test_the_same_address_cannot_be_connected_twice(self, api, user):
        api.post("/mailboxes/list/", CONNECT)
        status, body = api.post("/mailboxes/list/", CONNECT)
        assert status == 400 and "already connected" in body["error"]

    @pytest.mark.parametrize("override", [
        {"email": "not-an-email"},
        {"imap_port": 0},
        {"imap_port": 99999},
        {"imap_host": ""},
        {"password": ""},
    ])
    def test_invalid_connection_details_are_rejected(self, api, user, override):
        assert api.post("/mailboxes/list/", {**CONNECT, **override})[0] == 400


class TestListing:
    def test_mailboxes_carry_their_inbox_counts(self, api, mailbox, inbox, synced):
        inbox("<a@x>")
        inbox("<b@x>", flags=(b"\\Seen",), minutes_ago=2)
        synced()

        status, body = api.get("/mailboxes/list/")

        assert status == 200 and len(body) == 1
        assert body[0]["total_emails"] == 2 and body[0]["unread"] == 1

    def test_counts_ignore_archived_and_trashed_mail(self, api, mailbox, inbox, synced):
        inbox("<a@x>")
        inbox("<b@x>", minutes_ago=2)
        synced()
        first = str(email_metadata_col().find_one({})["_id"])
        api.post(f"/emails/trash/{first}/")

        assert api.get("/mailboxes/list/")[1][0]["total_emails"] == 1

    def test_a_single_mailbox_can_be_fetched(self, api, mailbox):
        status, body = api.get(f"/mailboxes/detail/{mailbox['id']}/")
        assert status == 200 and body["id"] == mailbox["id"]

    def test_an_unknown_or_malformed_id_is_a_404(self, api, user):
        assert api.get("/mailboxes/detail/not-an-object-id/")[0] == 404
        assert api.get("/mailboxes/detail/6a44b978facff92e6fc5c20b/")[0] == 404

    def test_mailboxes_of_other_users_are_invisible(self, api, mailbox, client):
        from .conftest import ApiClient

        other = ApiClient(client)
        other.login(email="other@example.com")

        assert other.get("/mailboxes/list/")[1] == []
        assert other.get(f"/mailboxes/detail/{mailbox['id']}/")[0] == 404

    def test_the_stored_password_is_never_returned(self, api, mailbox):
        body = api.get(f"/mailboxes/detail/{mailbox['id']}/")[1]
        assert "password" not in body and "encrypted_password" not in body


class TestEditing:
    def test_the_name_and_colour_can_be_changed(self, api, mailbox):
        status, body = api.patch(f"/mailboxes/detail/{mailbox['id']}/", {"name": "Personal", "color": "#ff0000"})
        assert status == 200 and body["name"] == "Personal" and body["color"] == "#ff0000"

    def test_connection_details_cannot_be_changed_this_way(self, api, mailbox):
        api.patch(f"/mailboxes/detail/{mailbox['id']}/", {"imap_host": "evil.example.com"})
        assert mailboxes_col().find_one({})["imap_host"] == "imap.example.com"

    def test_editing_an_unknown_mailbox_is_a_404(self, api, user):
        assert api.patch("/mailboxes/detail/6a44b978facff92e6fc5c20b/", {"name": "x"})[0] == 404


class TestRemoving:
    def test_removing_a_mailbox_removes_its_data(self, api, mailbox, inbox, synced, user):
        inbox("<a@x>", html="<p>hi</p>", ics=(
            "BEGIN:VCALENDAR\nBEGIN:VEVENT\nSUMMARY:Review\n"
            "DTSTART:20260601T100000Z\nDTEND:20260601T110000Z\nEND:VEVENT\nEND:VCALENDAR"))
        synced()
        email_id = str(email_metadata_col().find_one({})["_id"])
        api.post(f"/calendar/add/{email_id}/")

        status, _ = api.delete(f"/mailboxes/detail/{mailbox['id']}/")

        assert status == 204
        assert mailboxes_col().count_documents({}) == 0
        assert email_metadata_col().count_documents({}) == 0
        assert email_bodies_col().count_documents({}) == 0
        assert meetings_col().count_documents({"user_id": user["id"]}) == 0

    def test_removing_one_mailbox_keeps_the_others(self, api, mailbox, inbox, synced, imap_server):
        inbox("<a@x>")
        synced()
        status, second = api.post("/mailboxes/list/", {**CONNECT, "email": "other@example.com",
                                                  "username": "other@example.com", "name": "Other"})
        assert status == 201

        api.delete(f"/mailboxes/detail/{second['id']}/")

        assert mailboxes_col().count_documents({}) == 1
        assert email_metadata_col().count_documents({}) == 1

    def test_removing_an_unknown_mailbox_is_a_404(self, api, user):
        assert api.delete("/mailboxes/detail/6a44b978facff92e6fc5c20b/")[0] == 404


class TestGoogleConnect:
    def test_starting_the_flow_fails_clearly_when_oauth_is_not_configured(self, api, user):
        status, body = api.get("/mailboxes/google-auth/")
        assert status == 400 and "not configured" in body["error"]

    def test_the_callback_redirects_back_to_the_app_on_a_bad_request(self, client):
        response = client.get("/api/mailboxes/google-callback/")
        assert response.status_code == 302 and "gmail_connect=error" in response["Location"]
