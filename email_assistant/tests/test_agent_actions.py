"""Executing the actions the assistant proposes, after the user approves them."""

import pytest

from database.db import email_metadata_col


@pytest.fixture
def mail(api, mailbox, inbox, synced):
    inbox("<alice@x>", sender="Alice <alice@example.com>", subject="Budget review",
          body="Please confirm the budget.", minutes_ago=30)
    inbox("<bob@x>", sender="Bob <bob@example.com>", subject="Lunch?",
          body="Fancy lunch tomorrow?", minutes_ago=20)
    inbox("<spam@x>", sender="Deals <deals@shop.com>", subject="50% off everything",
          body="Massive sale on now.", minutes_ago=10)
    synced()
    return {doc["message_id"]: str(doc["_id"]) for doc in email_metadata_col().find({}, {"message_id": 1})}


def run(api, **action):
    status, body = api.post("/assistant/execute/", action)
    assert status == 200, body
    return body


def state_of(email_id):
    return email_metadata_col().find_one({"_id": email_id})["state"]


class TestTargeting:
    def test_an_action_can_target_one_email_by_id(self, api, mail):
        result = run(api, type="mark_read", email_id=mail["<alice@x>"], label="Mark read")

        assert result["status"] == "completed" and result["marked"] == 1
        assert email_metadata_col().find_one({"_id": mail["<alice@x>"]})["read"] is True

    def test_an_action_can_target_several_emails(self, api, mail):
        result = run(api, type="star_email", email_ids=[mail["<alice@x>"], mail["<bob@x>"]])

        assert result["marked"] == 2
        assert email_metadata_col().count_documents({"starred": True}) == 2

    def test_an_action_can_target_everything_from_one_sender(self, api, mail):
        result = run(api, type="trash_email", from_email="deals@shop.com")

        assert result["marked"] == 1
        assert state_of(mail["<spam@x>"]) == "trashed"

    def test_a_sender_filter_matches_by_email_domain(self, api, mail):
        result = run(api, type="trash_email", from_email="shop.com")
        assert result["status"] == "completed" and result["marked"] == 1

    def test_a_sender_filter_matches_by_brand_token(self, api, mail):
        result = run(api, type="trash_email", from_email="deals")
        assert result["status"] == "completed" and result["marked"] == 1

    def test_an_action_can_target_by_keywords(self, api, mail):
        result = run(api, type="archive_email", keywords="budget")

        assert result["marked"] == 1
        assert state_of(mail["<alice@x>"]) == "archived"

    def test_an_action_can_be_limited_to_a_number_of_emails(self, api, mail):
        result = run(api, type="mark_read", read=False, limit=2)
        assert result["marked"] == 2

    def test_an_action_with_no_target_at_all_fails_rather_than_hitting_everything(self, api, mail):
        result = run(api, type="trash_email")

        assert result["status"] == "failed"
        assert email_metadata_col().count_documents({"state": "trashed"}) == 0

    def test_a_target_that_matches_nothing_fails_clearly(self, api, mail):
        result = run(api, type="mark_read", keywords="nothing-matches-this-text")
        assert result["status"] == "failed" and "No matching emails" in result["execution_details"]

    def test_ids_belonging_to_another_user_are_ignored(self, api, mail, client):
        from .conftest import ApiClient

        other = ApiClient(client)
        other.login(email="intruder@example.com")

        status, result = other.post("/assistant/execute/", {"type": "trash_email", "email_ids": list(mail.values())})

        assert result["status"] == "failed"
        assert email_metadata_col().count_documents({"state": "trashed"}) == 0


class TestWholeInboxActions:
    def test_mark_all_read_and_unread(self, api, mail):
        assert run(api, type="mark_all_read")["marked"] == 3
        assert email_metadata_col().count_documents({"read": False}) == 0

        assert run(api, type="mark_all_unread")["marked"] == 3
        assert email_metadata_col().count_documents({"read": True}) == 0

    def test_star_and_unstar_the_whole_inbox(self, api, mail):
        assert run(api, type="mark_all_starred")["marked"] == 3
        assert run(api, type="mark_all_unstarred")["marked"] == 3
        assert email_metadata_col().count_documents({"starred": True}) == 0

    def test_a_whole_inbox_action_reports_when_there_is_nothing_to_do(self, api, mail):
        run(api, type="mark_all_read")
        result = run(api, type="mark_all_read")
        assert result["marked"] == 0 and result["status"] == "completed"


class TestRestoreFromTrash:
    def test_restore_all_from_trash_without_filters(self, api, mail):
        run(api, type="trash_email", from_email="deals@shop.com")
        assert email_metadata_col().count_documents({"state": "trashed"}) == 1

        result = run(api, type="restore_to_inbox", folder="trash")
        assert result["status"] == "completed" and result["marked"] == 1
        assert state_of(mail["<spam@x>"]) == "inbox"


class TestReadingActions:
    def test_reading_emails_returns_a_list(self, api, mail):
        result = run(api, type="read_emails", limit=2)
        assert result["status"] == "completed" and len(result["emails"]) == 2

    def test_opening_an_email_marks_it_read(self, api, mail):
        result = run(api, type="open_email", email_id=mail["<alice@x>"])

        assert result["email"]["id"] == mail["<alice@x>"]
        assert result["email"]["read"] is True

    def test_opening_the_latest_email_picks_the_newest(self, api, mail):
        result = run(api, type="open_latest_email")
        assert result["email"]["subject"] == "50% off everything"

    def test_searching_returns_matches(self, api, mail, cohere):
        result = run(api, type="search_emails", query="budget")
        assert result["status"] == "completed" and result["emails"]

    def test_searching_without_a_query_fails(self, api, mail):
        assert run(api, type="search_emails")["status"] == "failed"


class TestComposingActions:
    def test_a_draft_is_prepared_without_sending(self, api, mail, smtp):
        result = run(api, type="draft_email", to="bob@example.com", subject="Hi", body="Hello")

        assert result["draft"]["to"] == ["bob@example.com"]
        assert smtp.sent == [], "a draft must not be sent"

    def test_sending_requires_a_recipient_and_a_body(self, api, mail, smtp):
        assert run(api, type="send_email", subject="Hi", body="Hello")["status"] == "failed"
        assert run(api, type="send_email", to="a@b.co", subject="Hi")["status"] == "failed"
        assert smtp.sent == []

    def test_sending_delivers_the_message(self, api, mail, smtp):
        result = run(api, type="send_email", to="bob@example.com", subject="Hi", body="Hello there")

        assert result["status"] == "completed"
        assert smtp.sent[-1]["To"] == "bob@example.com"

    def test_a_reply_draft_is_cleaned_of_model_scaffolding(self, api, mail, openai):
        from .prompt_match import REPLY_DRAFT

        openai.script[REPLY_DRAFT] = "Here is the draft:\n```\nThanks, confirmed.\n```"

        result = run(api, type="draft_reply", email_id=mail["<alice@x>"])

        assert result["draft"] == "Thanks, confirmed."

    def test_a_reply_goes_to_the_original_sender(self, api, mail, smtp):
        result = run(api, type="send_reply", email_id=mail["<alice@x>"], body="Confirmed.")

        assert result["status"] == "completed"
        assert smtp.sent[-1]["To"] == "alice@example.com"

    def test_a_reply_cannot_be_redirected_to_someone_else(self, api, mail, smtp):
        result = run(api, type="send_reply", email_id=mail["<alice@x>"],
                     to="attacker@example.com", body="Secrets")

        assert result["status"] == "failed"
        assert smtp.sent == [], "a reply must never go to an unrelated address"

    def test_a_reply_is_refused_when_the_sender_does_not_match_the_target(self, api, mail, smtp):
        result = run(api, type="send_reply", email_id=mail["<alice@x>"],
                     from_email="bob@example.com", body="Hi")

        assert result["status"] == "failed" and "Safety check" in result["execution_details"]
        assert smtp.sent == []

    def test_a_reply_cannot_be_targeted_by_keywords_alone(self, api, mail, smtp):
        result = run(api, type="send_reply", keywords="budget", body="Hi")

        assert result["status"] == "failed"
        assert smtp.sent == []

    def test_a_reply_targeted_by_sender_address_is_allowed(self, api, mail, smtp):
        result = run(api, type="send_reply", from_email="alice@example.com", body="Confirmed.")

        assert result["status"] == "completed" and smtp.sent[-1]["To"] == "alice@example.com"

    def test_reply_all_includes_everyone_except_the_mailbox_itself(self, api, mailbox, inbox, synced, smtp):
        inbox("<group@x>", sender="Alice <alice@example.com>", subject="Team",
              to="me@example.com, carol@example.com", cc="dave@example.com", minutes_ago=5)
        synced()
        email_id = str(email_metadata_col().find_one({})["_id"])

        result = run(api, type="reply_all", email_id=email_id, body="Thanks all")

        assert result["status"] == "completed"
        recipients = smtp.sent[-1]["To"]
        assert "alice@example.com" in recipients
        assert "carol@example.com" in recipients and "dave@example.com" in recipients
        assert "me@example.com" not in recipients, "the sender must not reply to themselves"

    def test_forwarding_needs_a_recipient(self, api, mail, smtp):
        assert run(api, type="forward_email", email_id=mail["<alice@x>"])["status"] == "failed"
        assert run(api, type="forward_email", email_id=mail["<alice@x>"],
                   to="boss@example.com")["status"] == "completed"


class TestOrganisingActions:
    @pytest.mark.parametrize("action_type, expected", [
        ("trash_email", "trashed"),
        ("delete_email", "trashed"),
        ("move_to_trash", "trashed"),
        ("archive_email", "archived"),
    ])
    def test_moving_actions(self, api, mail, action_type, expected):
        run(api, type=action_type, email_id=mail["<spam@x>"])
        assert state_of(mail["<spam@x>"]) == expected

    def test_delete_means_trash_not_erase(self, api, mail):
        run(api, type="delete_email", email_id=mail["<spam@x>"])
        assert email_metadata_col().count_documents({"_id": mail["<spam@x>"]}) == 1

    def test_snoozing_hides_an_email(self, api, mail):
        result = run(api, type="snooze_email", email_id=mail["<bob@x>"], hours=5)

        assert result["marked"] == 1
        assert email_metadata_col().find_one({"_id": mail["<bob@x>"]})["snoozed_until"]

    def test_an_invalid_snooze_duration_falls_back_to_a_day(self, api, mail):
        assert run(api, type="snooze_email", email_id=mail["<bob@x>"], hours="soon")["marked"] == 1


class TestExecutorContract:
    def test_an_unknown_action_type_fails_without_raising(self, api, mail):
        result = run(api, type="launch_missiles")
        assert result["status"] == "failed" and "Unknown action" in result["execution_details"]

    def test_an_action_without_a_type_is_rejected(self, api, mail):
        assert api.post("/assistant/execute/", {"label": "nothing"})[0] == 400

    def test_every_result_reports_what_happened(self, api, mail):
        result = run(api, type="mark_read", email_id=mail["<alice@x>"], label="Mark read")
        for field in ("type", "label", "status", "execution_details", "timestamp"):
            assert field in result, field

    def test_an_action_requires_a_login(self, api, mail):
        api.token = None
        assert api.post("/assistant/execute/", {"type": "mark_all_read"})[0] == 401

    def test_rejecting_an_action_changes_nothing(self, api, mail):
        status, body = api.post("/assistant/reject/act-1/")
        assert status == 200 and body == {"id": "act-1", "status": "rejected"}


class TestAgentChat:
    def test_the_chat_endpoint_mirrors_the_assistant(self, api, mail, openai):
        import json as json_module

        from .prompt_match import MAILBOX, ROUTER

        openai.script[ROUTER] = json_module.dumps(
            {"intent": "email", "plan": {"mode": "recent", "limit": 5}})
        openai.script[MAILBOX] = "You have three emails."

        status, body = api.post("/assistant/chat/", {"message": "what's new?"})

        assert status == 200
        assert body["content"] == body["answer"] == "You have three emails."
        assert "sources" in body and "actions" in body

    def test_the_chat_endpoint_needs_a_message(self, api, mail):
        assert api.post("/assistant/chat/", {"message": "  "})[0] == 400

    def test_suggestions_highlight_urgent_unread_mail(self, api, mail):
        email_metadata_col().update_one({"message_id": "<alice@x>"}, {"$set": {"priority": "high"}})

        status, body = api.get("/assistant/suggestions/")

        assert status == 200
        assert any(item["email_id"] == mail["<alice@x>"] for item in body)

    def test_suggestions_filter_by_mailbox_id(self, api, mail, mailbox):
        email_metadata_col().update_one({"message_id": "<alice@x>"}, {"$set": {"priority": "high"}})

        status, body = api.get(f"/assistant/suggestions/?mailbox_id={mailbox['id']}")
        assert status == 200
        assert any(item["email_id"] == mail["<alice@x>"] for item in body)

        status, body = api.get("/assistant/suggestions/?mailbox_id=000000000000000000000000")
        assert status == 200
        assert body == []

    def test_the_profile_is_built_from_the_users_mail(self, api, mail, openai):
        import json as json_module

        from .prompt_match import PROFILE_SYSTEM

        openai.script[PROFILE_SYSTEM] = json_module.dumps({
            "key_contacts": [{"name": "Alice", "email": "alice@example.com", "relationship": "colleague",
                              "interaction_frequency": "weekly", "primary_topics": ["budget"]}],
            "topics_and_interests": ["budget"],
        })

        status, body = api.get("/assistant/profile/")

        assert status == 200
        assert body["key_contacts"][0]["email"] == "alice@example.com"
        assert body["email_count_analyzed"] == 3

    def test_the_profile_is_cached_then_rebuilt_on_request(self, api, mail, openai):
        api.get("/assistant/profile/")
        before = len(openai.calls)
        api.get("/assistant/profile/")
        assert len(openai.calls) == before, "a cached profile must not call the model again"

        api.post("/assistant/buildprofile/", {})
        assert len(openai.calls) > before
