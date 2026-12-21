"""Security checks: one user's data must never be reachable by another, and
user-supplied values must never be interpreted as database operators or headers.
"""

import pytest

from database.db import email_metadata_col, mailboxes_col, meetings_col, user_settings_col

from .conftest import MAILBOX_PASSWORD, ApiClient


@pytest.fixture
def victim(api, mailbox, inbox, synced, user):
    """A user with a mailbox, an email and a meeting, all owned by them."""
    inbox("<secret@x>", sender="Boss <boss@example.com>", subject="Confidential salary review",
          body="Private contents", minutes_ago=10,
          attachments=[("payroll.txt", b"secret numbers", "text/plain")])
    synced()
    email = email_metadata_col().find_one({})
    status, created = api.post("/calendar/meetings/", {"title": "Private 1:1",
                                              "start": "2026-12-01T10:00:00Z",
                                              "end": "2026-12-01T11:00:00Z"})
    assert status == 201
    return {
        "user_id": user["id"],
        "email_id": str(email["_id"]),
        "mailbox_id": mailbox["id"],
        "meeting_id": created["meeting"]["id"],
    }


@pytest.fixture
def attacker(client):
    session = ApiClient(client)
    session.login(email="attacker@example.com", name="Attacker")
    return session


class TestCrossUserAccess:
    """Knowing another user's id must not grant any access to it."""

    def test_another_users_email_cannot_be_read(self, attacker, victim):
        status, body = attacker.get(f"/emails/detail/{victim['email_id']}/")
        assert status == 404
        assert "Confidential" not in str(body)

    def test_another_users_email_does_not_appear_in_any_listing(self, attacker, victim):
        for folder in ("inbox", "sent", "trash", "archive", "spam", "star", "snoozed"):
            assert attacker.get("/emails/list/", folder=folder)[1]["total"] == 0, folder
        assert attacker.get("/emails/list/", keywords="Confidential")[1]["total"] == 0
        assert attacker.get("/calendar/emails/")[1]["total"] == 0

    def test_another_users_attachment_cannot_be_downloaded(self, attacker, victim):
        status, _ = attacker.get(f"/emails/attachment/{victim['email_id']}/0/")
        assert status == 404

    @pytest.mark.parametrize("action", ["archive", "trash", "spam", "restore", "delete"])
    def test_another_users_email_cannot_be_moved_or_deleted(self, attacker, victim, action):
        assert attacker.post(f"/emails/{action}/{victim['email_id']}/")[0] == 404
        assert email_metadata_col().find_one({"_id": victim["email_id"]})["state"] == "inbox"

    def test_another_users_email_cannot_be_flagged(self, attacker, victim):
        assert attacker.patch(f"/emails/update/{victim['email_id']}/", {"read": True})[0] == 404
        assert email_metadata_col().find_one({"_id": victim["email_id"]})["read"] is False

    def test_another_users_email_cannot_be_snoozed(self, attacker, victim):
        assert attacker.post(f"/emails/snooze/{victim['email_id']}/", {"hours": 5})[0] == 404

    def test_bulk_actions_silently_skip_other_users_emails(self, attacker, victim):
        status, body = attacker.post("/emails/bulk-trash/", {"email_ids": [victim["email_id"]]})
        assert status == 200 and body["processed"] == 0
        assert body["failed"] == [victim["email_id"]]
        assert email_metadata_col().find_one({"_id": victim["email_id"]})["state"] == "inbox"

    def test_delete_all_only_touches_the_callers_own_email(self, attacker, victim):
        attacker.post("/emails/delete-all/")
        assert email_metadata_col().count_documents({"_id": victim["email_id"]}) == 1

    def test_mark_all_read_only_touches_the_callers_own_email(self, attacker, victim):
        attacker.post("/emails/mark-all-read/")
        assert email_metadata_col().find_one({"_id": victim["email_id"]})["read"] is False

    def test_another_users_email_cannot_be_replied_to_or_forwarded(self, attacker, victim, smtp):
        assert attacker.post(f"/emails/reply/{victim['email_id']}/", {"body": "hi"})[0] == 400
        assert attacker.post(f"/emails/forward/{victim['email_id']}/",
                             {"to": ["x@example.com"]})[0] == 400
        assert smtp.sent == []

    def test_another_users_mailbox_cannot_be_read_edited_or_removed(self, attacker, victim):
        assert attacker.get(f"/mailboxes/detail/{victim['mailbox_id']}/")[0] == 404
        assert attacker.patch(f"/mailboxes/detail/{victim['mailbox_id']}/", {"name": "stolen"})[0] == 404
        assert attacker.delete(f"/mailboxes/detail/{victim['mailbox_id']}/")[0] == 404
        assert mailboxes_col().count_documents({"_id": __import__("bson").ObjectId(victim["mailbox_id"])}) == 1

    def test_another_users_mailbox_cannot_be_synced_or_stopped(self, attacker, victim):
        assert attacker.post(f"/mailboxes/sync/{victim['mailbox_id']}/", {})[0] == 404
        assert attacker.post(f"/mailboxes/stop-sync/{victim['mailbox_id']}/")[0] == 404

    def test_another_users_mailbox_cannot_be_used_to_send(self, attacker, victim, smtp):
        status, body = attacker.post("/emails/send/", {
            "mailbox_id": victim["mailbox_id"], "to": ["x@example.com"],
            "subject": "spoofed", "body": "sent from someone else's mailbox"})
        assert status == 400 and body["error"] == "Mailbox not found"
        assert smtp.sent == []

    def test_another_users_meeting_cannot_be_read_edited_or_removed(self, attacker, victim):
        assert attacker.get("/calendar/meetings/")[1]["meetings"] == []
        assert attacker.patch(f"/calendar/meeting/{victim['meeting_id']}/", {"title": "stolen"})[0] == 404
        assert attacker.delete(f"/calendar/meeting/{victim['meeting_id']}/")[0] == 404
        assert meetings_col().find_one({"_id": victim["meeting_id"]})["title"] == "Private 1:1"

    def test_another_users_email_cannot_be_turned_into_a_meeting(self, attacker, victim):
        assert attacker.post(f"/calendar/add/{victim['email_id']}/")[0] == 404
        assert attacker.post(f"/calendar/dismiss/{victim['email_id']}/")[0] == 404

    def test_another_users_email_cannot_be_asked_about(self, attacker, victim):
        assert attacker.post(f"/assistant/email/{victim['email_id']}/", {"query": "what is this?"})[0] == 404
        assert attacker.get(f"/assistant/replies/{victim['email_id']}/")[0] == 404
        assert attacker.get(f"/assistant/summary/{victim['email_id']}/")[0] == 404

    def test_the_assistant_never_cites_another_users_email(self, attacker, victim, openai):
        import json

        from .prompt_match import ROUTER

        openai.script[ROUTER] = json.dumps(
            {"intent": "email", "plan": {"mode": "recent", "limit": 50}})
        status, body = attacker.post("/assistant/ask/", {"query": "show me everything in my mailbox"})
        assert status == 200 and body["sources"] == []

    def test_an_approved_action_cannot_reach_another_users_email(self, attacker, victim):
        status, result = attacker.post("/assistant/execute/",
                                       {"type": "trash_email", "email_ids": [victim["email_id"]]})
        assert status == 200 and result["status"] == "failed"
        assert email_metadata_col().find_one({"_id": victim["email_id"]})["state"] == "inbox"

    def test_settings_are_not_shared_between_users(self, api, attacker, victim):
        api.patch("/settings/view/", {"occupation": "Chief Executive"})
        assert attacker.get("/settings/view/")[1]["occupation"] == ""
        attacker.patch("/settings/view/", {"occupation": "Intern"})
        assert api.get("/settings/view/")[1]["occupation"] == "Chief Executive"

    def test_contacts_are_scoped_to_the_caller(self, attacker, victim):
        assert attacker.get("/compose/contact/", email="boss@example.com")[0] == 404

    def test_counters_and_dashboards_show_nothing_of_another_user(self, attacker, victim):
        assert attacker.get("/emails/stats/")[1]["grand_total"] == 0
        assert attacker.get("/emails/folder-counts/")[1]["inbox_total"] == 0
        assert attacker.get("/emails/senders/")[1]["unique_senders_count"] == 0
        assert attacker.get("/insights/briefing/")[1]["stats"]["unread_total"] == 0
        assert attacker.get("/insights/metrics/")[1]["total_emails"] == 0
        assert attacker.get("/assistant/suggestions/")[1] == []

    def test_deleting_an_account_leaves_other_users_untouched(self, attacker, victim):
        attacker.post("/authentication/delete-account/")
        assert email_metadata_col().count_documents({"_id": victim["email_id"]}) == 1
        assert user_settings_col().count_documents({"user_id": victim["user_id"]}) == 1


class TestDatabaseOperatorInjection:
    """A value from the client must be treated as a value, never as a query operator."""

    OPERATORS = ({"$ne": None}, {"$gt": ""}, {"$regex": ".*"}, {"$exists": True})

    @pytest.mark.parametrize("payload", OPERATORS)
    def test_login_cannot_be_bypassed_with_an_operator(self, api, user, payload):
        status, _ = api.post("/authentication/login/", {"email": payload, "password": payload})
        assert status == 400, "an operator object must be refused as an email address"

    @pytest.mark.parametrize("payload", OPERATORS)
    def test_an_operator_in_a_filter_matches_nothing(self, api, mailbox, inbox, synced, payload):
        inbox("<a@x>", subject="Visible", minutes_ago=5)
        synced()
        for field in ("keywords", "from_email", "subject", "label"):
            status, body = api.get("/emails/list/", **{field: str(payload)})
            assert status == 200 and body["total"] == 0, f"{field} matched with {payload}"

    @pytest.mark.parametrize("payload", OPERATORS)
    def test_an_operator_in_an_approved_action_matches_nothing(self, api, mailbox, inbox,
                                                               synced, payload):
        inbox("<a@x>", minutes_ago=5)
        inbox("<b@x>", minutes_ago=6)
        synced()
        for field in ("label", "from_email", "subject", "keywords", "folder", "mailbox_id"):
            status, result = api.post("/assistant/execute/", {"type": "trash_email", field: payload})
            assert status == 200
            assert result["status"] == "failed", f"{field}={payload} selected emails"
        assert email_metadata_col().count_documents({"state": "trashed"}) == 0

    def test_an_operator_cannot_widen_a_bulk_action(self, api, mailbox, inbox, synced):
        inbox("<a@x>", minutes_ago=5)
        synced()
        status, body = api.post("/emails/bulk-trash/", {"email_ids": [{"$ne": None}]})
        assert status == 400 or body["processed"] == 0
        assert email_metadata_col().count_documents({"state": "trashed"}) == 0

    def test_a_regular_expression_in_a_filter_is_matched_literally(self, api, mailbox, inbox, synced):
        inbox("<a@x>", subject="Quarterly report", minutes_ago=5)
        synced()
        assert api.get("/emails/list/", subject=".*")[1]["total"] == 0
        assert api.get("/emails/list/", keywords="(")[1]["total"] == 0
        assert api.get("/emails/list/", from_email="^.*$")[1]["total"] == 0


class TestHeaderAndContentSafety:
    def test_an_attachment_name_cannot_break_out_of_the_header(self, api, mailbox, inbox, synced):
        from database.db import email_attachments_col

        inbox("<a@x>", attachments=[("invoice.txt", b"data", "text/plain")], minutes_ago=5)
        synced()
        email_id = str(email_metadata_col().find_one({})["_id"])
        # A filename a mail server could supply, carrying header separators.
        email_attachments_col().update_one(
            {"email_id": email_id, "index": 0},
            {"$set": {"filename": 'in"voice\r\nX-Injected: yes.txt'}},
        )

        response = api._client.get(f"/api/emails/attachment/{email_id}/0/",
                                   HTTP_AUTHORIZATION=f"Bearer {api.token}")

        assert response.status_code == 200
        assert "X-Injected" not in response
        assert "\r" not in response["Content-Disposition"] and "\n" not in response["Content-Disposition"]

    def test_html_in_an_email_is_returned_as_data_not_executed(self, api, mailbox, inbox, synced):
        """The API returns the HTML as-is; rendering safely is the client's job."""
        inbox("<a@x>", html="<p>hi</p><script>alert(1)</script>", minutes_ago=5)
        synced()
        email_id = str(email_metadata_col().find_one({})["_id"])

        status, body = api.get(f"/emails/detail/{email_id}/")

        assert status == 200
        assert body["body_is_html"] is True
        assert "<script>" in body["body"], "the body is data, returned verbatim"
        assert "application/json" in api._client.get(
            f"/api/emails/detail/{email_id}/", HTTP_AUTHORIZATION=f"Bearer {api.token}")["Content-Type"]

    def test_a_password_is_never_returned_or_logged_back(self, api, user):
        status, body = api.post("/mailboxes/list/", {
            "name": "Work", "email": "me@example.com", "username": "me@example.com",
            "password": MAILBOX_PASSWORD, "imap_host": "imap.example.com", "imap_port": 993,
            "smtp_host": "smtp.example.com", "smtp_port": 587,
        })
        assert status == 201
        assert MAILBOX_PASSWORD not in str(body)
        assert "password" not in body and "encrypted_password" not in body

    def test_a_user_record_never_exposes_the_password_hash(self, api, user):
        assert "password_hash" not in str(api.get("/authentication/me/")[1])

    def test_admin_listings_never_expose_password_hashes(self, api, user, client):
        from database.db import users_col

        users_col().update_one({"email": "user@example.com"}, {"$set": {"is_admin": True}})
        for path in ("/administration/users/", "/administration/stats/", "/administration/mailboxes/"):
            assert "password_hash" not in str(api.get(path)[1]), path
