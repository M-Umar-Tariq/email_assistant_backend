"""Settings, labelling, the dashboard briefing, analytics and compose helpers."""

import json
from datetime import timedelta

import pytest

from database.db import email_metadata_col
from .prompt_match import BRIEFING, DRAFT, LABEL_BATCH, REWRITE


class TestSettings:
    def test_defaults_are_created_on_first_read(self, api, user):
        status, body = api.get("/settings/view/")

        assert status == 200
        assert body["auto_labeling"] is True and body["ai_label_rules"] == []
        assert body["onboarding_completed"] is False

    def test_settings_can_be_updated(self, api, user):
        status, body = api.patch("/settings/view/", {"occupation": "Engineer", "daily_briefing": False,
                                                "sync_range_months": 6})

        assert status == 200
        assert body["occupation"] == "Engineer" and body["daily_briefing"] is False
        assert api.get("/settings/view/")[1]["sync_range_months"] == 6

    def test_label_rules_are_deduplicated_and_capped(self, api, user):
        rules = [{"name": "Work", "instruction": "work things"},
                 {"name": "work", "instruction": "duplicate"},
                 {"name": "", "instruction": "nameless"}]

        body = api.patch("/settings/view/", {"ai_label_rules": rules})[1]

        assert [rule["name"] for rule in body["ai_label_rules"]] == ["Work"]

    @pytest.mark.parametrize("payload", [
        {"sync_range_months": 0}, {"sync_range_months": 500}, {"daily_briefing": "yes please"},
    ])
    def test_invalid_settings_are_rejected(self, api, user, payload):
        assert api.patch("/settings/view/", payload)[0] == 400

    def test_settings_are_private_to_each_user(self, api, user, client):
        from .conftest import ApiClient

        api.patch("/settings/view/", {"occupation": "Engineer"})
        other = ApiClient(client)
        other.login(email="other@example.com")

        assert other.get("/settings/view/")[1]["occupation"] == ""


class TestLabelling:
    def test_labels_are_applied_during_sync_from_the_users_rules(self, api, mailbox, inbox, synced, openai):
        api.patch("/settings/view/", {"ai_label_rules": [{"name": "Finance", "instruction": "money"}]})
        openai.script[LABEL_BATCH] = '[["Finance"]]'
        inbox("<inv@x>", subject="Invoice 1", minutes_ago=5)

        synced()

        assert email_metadata_col().find_one({})["labels"] == ["Finance"]

    def test_labels_the_model_invents_are_ignored(self, api, mailbox, inbox, synced, openai):
        api.patch("/settings/view/", {"ai_label_rules": [{"name": "Finance", "instruction": "money"}]})
        openai.script[LABEL_BATCH] = '[["Finance", "MadeUp"]]'
        inbox("<inv@x>", minutes_ago=5)

        synced()

        assert email_metadata_col().find_one({})["labels"] == ["Finance"]

    def test_no_labels_are_applied_when_the_feature_is_off(self, api, mailbox, inbox, synced, openai):
        api.patch("/settings/view/", {"ai_label_rules": [{"name": "Finance", "instruction": "money"}],
                                 "auto_labeling": False})
        openai.script[LABEL_BATCH] = '[["Finance"]]'
        inbox("<inv@x>", minutes_ago=5)

        synced()

        assert email_metadata_col().find_one({})["labels"] == []

    def test_relabelling_reports_how_many_emails_it_will_process(self, api, mailbox, inbox, synced, openai):
        api.patch("/settings/view/", {"ai_label_rules": [{"name": "Finance", "instruction": "money"}]})
        for index in range(2):
            inbox(f"<m{index}@x>", minutes_ago=index + 1)
        synced()
        openai.script[LABEL_BATCH] = '[["Finance"], ["Finance"]]'

        status, body = api.post("/settings/relabel/")

        assert status == 202 and body["updated"] == 2
        assert email_metadata_col().count_documents({"labels": "Finance"}) == 2

    def test_relabelling_an_empty_mailbox_does_nothing(self, api, user):
        status, body = api.post("/settings/relabel/")
        assert status == 202 and body["updated"] == 0 and body["status"] == "nothing_to_do"


class TestBriefing:
    def test_the_briefing_summarises_the_inbox(self, api, mailbox, inbox, synced):
        inbox("<a@x>", minutes_ago=5)
        inbox("<b@x>", minutes_ago=10, flags=(b"\\Seen",))
        synced()
        email_metadata_col().update_one({"message_id": "<a@x>"}, {"$set": {"priority": "high"}})

        status, body = api.get("/insights/briefing/")

        assert status == 200
        assert body["stats"]["unread_total"] == 1
        assert body["stats"]["high_priority"] == 1
        assert body["mailboxes"][0]["id"] == mailbox["id"]
        assert body["mailboxes"][0]["unread"] == 1

    def test_the_briefing_counts_only_todays_meetings_still_to_come(self, api, mailbox, user, monkeypatch):
        from datetime import datetime, timezone

        from api.controllers.calendar import services as calendar_services

        anchor = datetime(2026, 6, 15, 12, 0, 0, tzinfo=timezone.utc)
        real_datetime = calendar_services.datetime

        class PatchedDatetime(real_datetime):
            @classmethod
            def now(cls, tz=None):
                if tz is not None:
                    return anchor.astimezone(tz)
                return anchor

        monkeypatch.setattr(calendar_services, "datetime", PatchedDatetime)

        api.post("/calendar/meetings/", {"title": "Earlier", "start": (anchor - timedelta(hours=3)).isoformat(),
                                "end": (anchor - timedelta(hours=2)).isoformat()})
        api.post("/calendar/meetings/", {"title": "Later", "start": (anchor + timedelta(hours=2)).isoformat(),
                                "end": (anchor + timedelta(hours=3)).isoformat()})

        stats = api.get("/insights/briefing/")[1]["stats"]

        assert stats["meetings_today_count"] == 1
        assert stats["next_meeting"]["title"] == "Later"

    def test_the_ai_briefing_summarises_per_mailbox(self, api, mailbox, inbox, synced, openai):
        inbox("<a@x>", sender="Alice <alice@example.com>", subject="Budget", minutes_ago=5)
        synced()
        openai.script[BRIEFING] = json.dumps(
            {"summaries": [{"index": 0, "summary": "• Alice sent the budget"}]})

        status, body = api.get("/insights/ai-briefing/")

        assert status == 200
        assert body["briefing"][0]["summary"] == "• Alice sent the budget"
        assert body["briefing"][0]["today_count"] == 1

    def test_the_ai_briefing_says_so_when_there_is_no_mail(self, api, mailbox):
        status, body = api.get("/insights/ai-briefing/")
        assert status == 200 and body["briefing"][0]["summary"] == "No emails received today."


class TestAnalytics:
    @pytest.fixture
    def history(self, api, mailbox, inbox, synced):
        inbox("<today1@x>", sender="Alice <alice@example.com>", minutes_ago=30)
        inbox("<today2@x>", sender="Alice <alice@example.com>", minutes_ago=60)
        inbox("<old@x>", sender="Bob <bob@example.com>", minutes_ago=60 * 24 * 20)
        synced()
        return api

    def test_the_overview_compares_with_the_previous_period(self, history):
        status, body = history.get("/insights/overview/", days=7)
        assert status == 200 and body["total_received"] == 2 and body["period_days"] == 7

    def test_volume_returns_one_point_per_day(self, history):
        status, body = history.get("/insights/volume/", days=7)
        assert status == 200 and len(body) == 7 and sum(day["received"] for day in body) == 2

    def test_top_senders_are_ranked(self, history):
        status, body = history.get("/insights/senders/")
        assert status == 200 and body[0]["email"] == "alice@example.com" and body[0]["count"] == 2

    def test_metrics_cover_totals_and_contacts(self, history):
        status, body = history.get("/insights/metrics/")
        assert status == 200 and body["total_emails"] == 3 and body["active_contacts"] == 1

    def test_sent_mail_is_not_counted_as_received(self, history, mailbox, smtp):
        history.post("/emails/send/", {"mailbox_id": mailbox["id"], "to": ["x@example.com"],
                                       "subject": "Hi", "body": "Hello"})

        assert history.get("/insights/overview/", days=7)[1]["total_received"] == 2

    def test_categories_only_count_the_users_own_labels(self, history):
        email_metadata_col().update_one({"message_id": "<today1@x>"}, {"$set": {"labels": ["Finance", "Ghost"]}})
        history.patch("/settings/view/", {"ai_label_rules": [{"name": "Finance", "instruction": "money"}]})

        status, body = history.get("/insights/categories/", days=7)

        assert status == 200 and body == [{"name": "Finance", "value": 1}]

    @pytest.mark.parametrize("path", ["overview", "volume", "categories", "metrics"])
    def test_a_bad_day_count_is_rejected(self, history, path):
        assert history.get(f"/insights/{path}/", days="lots")[0] == 400

    def test_a_bad_sender_limit_is_rejected(self, history):
        assert history.get("/insights/senders/", limit="many")[0] == 400


class TestComposeHelpers:
    def test_a_draft_is_generated_with_the_senders_name(self, api, user, openai):
        openai.script[DRAFT] = "Dear Bob,\n\nThanks.\n\nUmar"

        status, body = api.post("/compose/generate/", {"to": "bob@example.com", "subject": "Thanks",
                                                       "context": "thank him", "sender_name": "Umar"})

        assert status == 200 and "Umar" in body["draft"]
        assert "Umar" in openai.calls[-1]["system"], "the signature name must reach the model"

    def test_text_can_be_rewritten(self, api, user, openai):
        openai.script[REWRITE] = "Shorter text."

        assert api.post("/compose/rewrite/", {"text": "long text", "action": "shorten"})[1]["rewritten"]

    def test_rewriting_needs_text(self, api, user):
        assert api.post("/compose/rewrite/", {"text": "  "})[0] == 400

    def test_contact_history_is_summarised(self, api, mailbox, inbox, synced):
        inbox("<a@x>", sender="Alice <alice@example.com>", subject="First", minutes_ago=30)
        inbox("<b@x>", sender="Alice <ALICE@example.com>", subject="Second", minutes_ago=10)
        synced()

        status, body = api.get("/compose/contact/", email="alice@example.com")

        assert status == 200 and body["total_emails"] == 2
        assert body["recent_subjects"][0] == "Second"

    def test_an_unknown_contact_is_a_404(self, api, mailbox):
        assert api.get("/compose/contact/", email="nobody@example.com")[0] == 404
        assert api.get("/compose/contact/")[0] == 400


class TestFeedback:
    def test_feedback_is_accepted(self, api, user):
        status, body = api.post("/feedback/submit/", {"message": "Love the app", "category": "idea"})
        assert status == 201 and body["status"] == "received"

    def test_an_unknown_category_falls_back_to_general(self, api, user):
        from database.db import feedback_col

        api.post("/feedback/submit/", {"message": "Hello", "category": "nonsense"})
        assert feedback_col().find_one({})["category"] == "general"

    @pytest.mark.parametrize("message", ["", "   ", "x" * 9000])
    def test_invalid_messages_are_rejected(self, api, user, message):
        assert api.post("/feedback/submit/", {"message": message})[0] == 400


class TestAutomaticSyncSetting:
    """How often the background worker syncs is chosen by the user, in the app."""

    def test_a_new_account_has_a_sensible_default(self, api, user):
        from api.controllers.settings.services import (AUTO_SYNC_CHOICES,
                                                       DEFAULT_AUTO_SYNC_MINUTES)

        body = api.get("/settings/view/")[1]

        assert body["auto_sync_minutes"] == DEFAULT_AUTO_SYNC_MINUTES
        assert body["auto_sync_minutes"] in AUTO_SYNC_CHOICES

    def test_the_user_can_choose_a_different_interval(self, api, user):
        status, body = api.patch("/settings/view/", {"auto_sync_minutes": 60})

        assert status == 200 and body["auto_sync_minutes"] == 60
        assert api.get("/settings/view/")[1]["auto_sync_minutes"] == 60

    def test_the_user_can_switch_it_off(self, api, user):
        status, body = api.patch("/settings/view/", {"auto_sync_minutes": 0})

        assert status == 200 and body["auto_sync_minutes"] == 0

    @pytest.mark.parametrize("value", [1, 3, 7, -5, 99999, "soon", None])
    def test_an_interval_nobody_can_pick_is_refused(self, api, user, value):
        status, body = api.patch("/settings/view/", {"auto_sync_minutes": value})

        assert status == 400, f"{value} should not be accepted"
        assert "error" in body

    def test_changing_it_leaves_the_other_settings_alone(self, api, user):
        api.patch("/settings/view/", {"occupation": "Finance lead"})

        api.patch("/settings/view/", {"auto_sync_minutes": 30})

        body = api.get("/settings/view/")[1]
        assert body["occupation"] == "Finance lead"
        assert body["auto_sync_minutes"] == 30
