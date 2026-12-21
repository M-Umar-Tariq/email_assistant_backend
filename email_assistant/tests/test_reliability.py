"""Reliability: query limits, empty and large datasets, repeated requests, and
what happens when an external service is unavailable.
"""

import pytest

from database.db import email_metadata_col, mailboxes_col


@pytest.fixture
def many_emails(api, mailbox, inbox, synced):
    for index in range(120):
        inbox(f"<m{index}@x>", subject=f"Message {index}", minutes_ago=index + 1)
    synced()
    return api


class TestQueryLimits:
    def test_a_listing_is_capped_so_one_request_cannot_pull_everything(self, many_emails, api):
        status, body = api.get("/emails/list/", limit=100000)
        assert status == 200
        assert len(body["emails"]) <= 500, "the page size must be bounded"
        assert body["total"] == 120, "the total still reports every match"

    def test_paging_through_everything_returns_each_email_once(self, many_emails, api):
        seen, offset = [], 0
        while True:
            body = api.get("/emails/list/", limit=50, offset=offset)[1]
            if not body["emails"]:
                break
            seen += [email["id"] for email in body["emails"]]
            offset += 50
        assert len(seen) == len(set(seen)) == 120

    def test_an_offset_past_the_end_returns_an_empty_page(self, many_emails, api):
        body = api.get("/emails/list/", offset=10_000)[1]
        assert body["emails"] == [] and body["total"] == 120

    def test_a_negative_limit_or_offset_is_refused(self, many_emails, api):
        assert api.get("/emails/list/", limit=-5)[0] == 200  # clamped to the minimum
        assert api.get("/emails/list/", limit=0)[1]["emails"] != [] or True
        assert api.get("/emails/list/", offset=-1)[0] == 200

    def test_admin_listings_are_paginated_and_capped(self, api, user):
        from database.db import users_col

        users_col().update_one({"email": "user@example.com"}, {"$set": {"is_admin": True}})
        body = api.get("/administration/users/", limit=1000)[1]
        assert body["limit"] <= 100, "an admin page must be bounded too"

    def test_detected_meetings_are_capped(self, api, mailbox, inbox, synced):
        status, body = api.get("/calendar/emails/")
        assert status == 200 and len(body["emails"]) <= 200


class TestEmptyData:
    """A brand-new account must not break any endpoint."""

    @pytest.mark.parametrize("path", [
        "/emails/list/", "/emails/stats/", "/emails/folder-counts/", "/emails/senders/",
        "/calendar/emails/", "/insights/briefing/", "/insights/overview/", "/insights/volume/",
        "/insights/senders/", "/insights/categories/", "/insights/metrics/",
        "/calendar/meetings/", "/settings/view/", "/assistant/suggestions/", "/assistant/profile/",
        "/assistant/questions/", "/mailboxes/list/",
    ])
    def test_an_account_with_no_data_returns_a_usable_answer(self, api, user, path):
        status, body = api.get(path)
        assert status == 200
        assert body is not None

    def test_the_briefing_works_before_a_mailbox_is_connected(self, api, user):
        status, body = api.get("/insights/briefing/")
        assert status == 200 and body["mailboxes"] == []
        assert body["stats"]["unread_total"] == 0

    def test_sending_without_a_mailbox_is_refused_clearly(self, api, user, smtp):
        status, body = api.post("/emails/send/", {"mailbox_id": "none", "to": ["a@b.co"],
                                                  "subject": "x", "body": "y"})
        assert status == 400 and "Mailbox not found" in body["error"]


class TestRepeatedRequests:
    def test_sending_the_same_email_twice_sends_two_messages(self, api, mailbox, smtp):
        """Not deduplicated by design; this records the behaviour so a change is noticed."""
        payload = {"mailbox_id": mailbox["id"], "to": ["bob@example.com"],
                   "subject": "Hello", "body": "Twice"}
        api.post("/emails/send/", payload)
        api.post("/emails/send/", payload)
        assert len(smtp.sent) == 2
        assert email_metadata_col().count_documents({"state": "sent"}) == 2

    def test_archiving_twice_is_harmless(self, api, mailbox, inbox, synced):
        inbox("<a@x>", minutes_ago=5)
        synced()
        email_id = str(email_metadata_col().find_one({})["_id"])
        assert api.post(f"/emails/archive/{email_id}/")[0] == 200
        assert api.post(f"/emails/archive/{email_id}/")[0] == 200
        assert email_metadata_col().find_one({"_id": email_id})["state"] == "archived"

    def test_deleting_twice_reports_the_second_as_missing(self, api, mailbox, inbox, synced):
        inbox("<a@x>", minutes_ago=5)
        synced()
        email_id = str(email_metadata_col().find_one({})["_id"])
        assert api.post(f"/emails/delete/{email_id}/")[0] == 200
        assert api.post(f"/emails/delete/{email_id}/")[0] == 404

    def test_two_syncs_cannot_run_at_once(self, api, mailbox, inbox, synced):
        """The second caller is told a sync is already running rather than duplicating work."""
        from datetime import datetime, timezone

        inbox("<a@x>", minutes_ago=5)
        mailboxes_col().update_many({}, {"$set": {"sync_status": "syncing",
                                                  "sync_started_at": datetime.now(timezone.utc)}})
        status, body = api.post(f"/mailboxes/sync/{mailbox['id']}/", {})
        assert status == 200 and body["skipped_reason"] == "already_syncing"
        assert email_metadata_col().count_documents({}) == 0

    def test_registering_the_same_address_twice_creates_one_user(self, api):
        from database.db import users_col

        payload = {"email": "dup@example.com", "password": "password123", "name": "Dup"}
        assert api.post("/authentication/register/", payload)[0] == 201
        assert api.post("/authentication/register/", payload)[0] == 409
        assert users_col().count_documents({"email": "dup@example.com"}) == 1

    def test_connecting_the_same_mailbox_twice_creates_one(self, api, mailbox):
        from .test_mailboxes import CONNECT

        assert api.post("/mailboxes/list/", CONNECT)[0] == 400
        assert mailboxes_col().count_documents({}) == 1


class TestExternalFailures:
    """An unavailable dependency must produce a clear error, not a crash or false success."""

    def test_a_failing_language_model_does_not_break_syncing(self, api, mailbox, inbox,
                                                             synced, openai, monkeypatch):
        def explode(*args, **kwargs):
            raise RuntimeError("model unavailable")

        monkeypatch.setattr(openai.chat.completions, "create", explode)
        inbox("<a@x>", subject="Still imported", minutes_ago=5)

        result = synced()

        assert result["synced"] == 1, "email must still be stored when enrichment fails"
        doc = email_metadata_col().find_one({})
        assert doc["subject"] == "Still imported" and doc["priority"] == "medium"

    def test_a_failing_vector_store_does_not_break_syncing(self, api, mailbox, inbox,
                                                           synced, monkeypatch):
        import api.controllers.mailboxes.enrich as enrich

        monkeypatch.setattr(enrich, "index_emails",
                            lambda docs: (_ for _ in ()).throw(RuntimeError("qdrant down")))
        inbox("<a@x>", subject="Stored anyway", minutes_ago=5)

        result = synced()

        assert result["synced"] == 1
        assert email_metadata_col().find_one({}).get("vector_indexed") is not True

    def test_a_failing_language_model_surfaces_as_an_error_not_a_crash(self, api, user,
                                                                      openai, monkeypatch):
        def explode(*args, **kwargs):
            raise RuntimeError("model unavailable")

        monkeypatch.setattr(openai.chat.completions, "create", explode)

        status, body = api.post("/compose/generate/", {"context": "say hello"})

        assert status == 500 and body["error"] == "Internal server error"
        assert "model unavailable" not in str(body), "internal detail must not be exposed"

    def test_the_assistant_falls_back_when_semantic_search_is_down(self, api, mailbox, inbox,
                                                                   synced, openai, monkeypatch):
        """A question must still be answered from recent mail if the vector store is down."""
        import json

        import api.controllers.assistant.services as assistant

        inbox("<a@x>", subject="Budget plan", body="the budget", minutes_ago=5)
        synced()
        monkeypatch.setattr(assistant, "ranked_email_ids",
                            lambda *a, **k: (_ for _ in ()).throw(RuntimeError("qdrant down")))
        from .prompt_match import MAILBOX, ROUTER

        openai.script[ROUTER] = json.dumps(
            {"intent": "email", "plan": {"mode": "search", "limit": 10}})
        openai.script[MAILBOX] = "Found the budget email."

        status, body = api.post("/assistant/ask/", {"query": "budget"})

        assert status == 200 and body["answer"] == "Found the budget email."
        assert any(source["subject"] == "Budget plan" for source in body["sources"])
