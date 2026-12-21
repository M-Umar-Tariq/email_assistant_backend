"""The admin surface: access control, statistics and user management."""

import pytest

from database.db import email_metadata_col, refresh_tokens_col, users_col

ADMIN_EMAIL = "admin@example.com"  # listed in ADMIN_EMAILS for the test settings


@pytest.fixture
def admin(client):
    from .conftest import ApiClient

    session = ApiClient(client)
    session.login(email=ADMIN_EMAIL, name="Admin")
    return session


@pytest.fixture
def regular(api, mailbox, inbox, synced):
    inbox("<a@x>")
    inbox("<b@x>", flags=(b"\\Seen",), minutes_ago=2)
    synced()
    return api


class TestAccessControl:
    @pytest.mark.parametrize("path", [
        "/administration/stats/", "/administration/activity/", "/administration/users/", "/administration/mailboxes/", "/administration/feedback/",
    ])
    def test_a_normal_user_is_refused(self, regular, path):
        status, body = regular.get(path)
        assert status == 403 and "Admin access" in body["error"]

    @pytest.mark.parametrize("path", [
        "/administration/stats/", "/administration/activity/", "/administration/users/", "/administration/mailboxes/", "/administration/feedback/",
    ])
    def test_an_anonymous_request_is_refused(self, api, path):
        api.token = None
        assert api.get(path)[0] == 401

    def test_an_address_in_the_allowlist_is_an_admin(self, admin):
        assert admin.get("/administration/stats/")[0] == 200

    def test_the_is_admin_flag_also_grants_access(self, api, user):
        users_col().update_one({"email": "user@example.com"}, {"$set": {"is_admin": True}})
        assert api.get("/administration/stats/")[0] == 200


class TestStatistics:
    def test_the_dashboard_reports_real_totals(self, regular, admin):
        status, stats = admin.get("/administration/stats/")

        assert status == 200
        assert stats["users"] == 2 and stats["mailboxes"] == 1
        assert stats["emails_indexed"] == 2
        assert stats["engagement"]["unread"] == 1 and stats["engagement"]["read"] == 1
        assert stats["mongodb_ok"] is True
        assert stats["averages"]["emails_per_user"] == 1.0

    def test_statistics_survive_an_empty_database(self, admin):
        status, stats = admin.get("/administration/stats/")
        assert status == 200 and stats["emails_indexed"] == 0
        assert stats["averages"]["emails_per_user"] >= 0

    def test_recent_activity_lists_signups_and_mailboxes(self, regular, admin):
        status, events = admin.get("/administration/activity/")

        assert status == 200
        kinds = {event["type"] for event in events}
        assert "user_registered" in kinds and "mailbox_added" in kinds

    def test_activity_respects_the_limit(self, regular, admin):
        assert len(admin.get("/administration/activity/", limit=1)[1]) == 1


class TestUserManagement:
    def test_users_are_listed_with_their_counts(self, regular, admin):
        status, body = admin.get("/administration/users/")

        assert status == 200 and body["total"] == 2
        listed = {row["email"]: row for row in body["users"]}
        assert listed["user@example.com"]["mailbox_count"] == 1
        assert listed["user@example.com"]["email_count"] == 2

    def test_users_can_be_searched(self, regular, admin):
        body = admin.get("/administration/users/", q="user@")[1]
        assert body["total"] == 1 and body["users"][0]["email"] == "user@example.com"

    def test_the_user_list_is_paginated(self, regular, admin):
        body = admin.get("/administration/users/", page=1, limit=1)[1]
        assert len(body["users"]) == 1 and body["total"] == 2

    def test_a_user_detail_page_shows_their_mailboxes(self, regular, admin):
        user_id = admin.get("/administration/users/", q="user@")[1]["users"][0]["id"]

        status, body = admin.get(f"/administration/user/{user_id}/")

        assert status == 200
        assert body["user"]["email"] == "user@example.com"
        assert len(body["mailboxes"]) == 1
        assert body["email_stats"]["total_unread"] == 1

    def test_a_malformed_user_id_is_a_404_not_a_crash(self, admin):
        assert admin.get("/administration/user/not-an-object-id/")[0] == 404
        assert admin.get("/administration/user/6a44b978facff92e6fc5c20b/")[0] == 404

    def test_disabling_a_user_revokes_their_sessions(self, api, regular, admin):
        user_id = admin.get("/administration/users/", q="user@")[1]["users"][0]["id"]

        status, body = admin.patch(f"/administration/user/{user_id}/", {"disabled": True})

        assert status == 200 and body["user"]["disabled"] is True
        assert refresh_tokens_col().count_documents({"user_id": user_id}) == 0
        assert api.get("/authentication/me/")[0] == 403, "a disabled user loses access immediately"

    def test_a_user_can_be_re_enabled(self, api, regular, admin):
        user_id = admin.get("/administration/users/", q="user@")[1]["users"][0]["id"]
        admin.patch(f"/administration/user/{user_id}/", {"disabled": True})

        admin.patch(f"/administration/user/{user_id}/", {"disabled": False})

        assert api.get("/authentication/me/")[0] == 200

    def test_admins_cannot_lock_themselves_out(self, admin):
        own_id = admin.get("/administration/users/", q=ADMIN_EMAIL)[1]["users"][0]["id"]

        assert admin.patch(f"/administration/user/{own_id}/", {"disabled": True})[0] == 400
        assert admin.patch(f"/administration/user/{own_id}/", {"is_admin": False})[0] == 400
        assert admin.delete(f"/administration/user/{own_id}/")[0] == 400

    @pytest.mark.parametrize("payload", [{}, {"disabled": "yes"}, {"is_admin": 1}])
    def test_invalid_patches_are_rejected(self, regular, admin, payload):
        user_id = admin.get("/administration/users/", q="user@")[1]["users"][0]["id"]
        assert admin.patch(f"/administration/user/{user_id}/", payload)[0] == 400

    def test_deleting_a_user_removes_all_their_data(self, regular, admin):
        user_id = admin.get("/administration/users/", q="user@")[1]["users"][0]["id"]

        status, body = admin.delete(f"/administration/user/{user_id}/")

        assert status == 200 and body["deleted"] is True
        assert users_col().count_documents({"_id": user_id}) == 0
        assert email_metadata_col().count_documents({"user_id": user_id}) == 0

    def test_deleting_an_unknown_user_is_a_404(self, admin):
        assert admin.delete("/administration/user/6a44b978facff92e6fc5c20b/")[0] == 404


class TestMailboxesAndFeedback:
    def test_all_mailboxes_are_listed_with_their_owner(self, regular, admin):
        status, body = admin.get("/administration/mailboxes/")

        assert status == 200 and body["total"] == 1
        row = body["mailboxes"][0]
        assert row["user_email"] == "user@example.com" and row["email_count"] == 2

    def test_mailboxes_can_be_filtered_by_sync_status(self, regular, admin):
        assert admin.get("/administration/mailboxes/", sync_status="synced")[1]["total"] == 1
        assert admin.get("/administration/mailboxes/", sync_status="error")[1]["total"] == 0

    def test_feedback_is_listed_for_admins(self, regular, admin):
        regular.post("/feedback/submit/", {"message": "The search is great", "category": "idea"})

        status, body = admin.get("/administration/feedback/")

        assert status == 200 and body["total"] == 1
        assert body["feedback"][0]["message"] == "The search is great"
        assert body["feedback"][0]["user_email"] == "user@example.com"

    def test_feedback_can_be_filtered_by_category(self, regular, admin):
        regular.post("/feedback/submit/", {"message": "Crash on open", "category": "bug"})
        regular.post("/feedback/submit/", {"message": "Add dark mode", "category": "idea"})

        assert admin.get("/administration/feedback/", category="bug")[1]["total"] == 1
        assert admin.get("/administration/feedback/", category="all")[1]["total"] == 2
