"""The assistant: routing, retrieval, per-email questions, summaries and inbox filters."""

import json

import pytest

from database.db import email_metadata_col


@pytest.fixture
def conversation(api, mailbox, inbox, synced):
    inbox("<proj@x>", sender="Alice <alice@example.com>", subject="Budget review",
          body="Can we review the ebike budget on Friday?", minutes_ago=30)
    inbox("<reply@x>", sender="Bob <bob@example.com>", subject="Re: Budget review",
          body="Friday works for me.", minutes_ago=20, in_reply_to="<proj@x>")
    inbox("<other@x>", sender="News <news@daily.com>", subject="Daily digest",
          body="Unrelated newsletter content.", minutes_ago=10)
    synced()
    return {doc["message_id"]: str(doc["_id"]) for doc in email_metadata_col().find({}, {"message_id": 1})}


def route_as(openai, intent="email", **plan):
    """Script the router's reply."""
    payload = {"intent": intent, "plan": {**{"mode": "recent", "limit": 10}, **plan} if intent == "email" else None}
    openai.script["You route messages"] = json.dumps(payload)


class TestRouting:
    def test_a_greeting_gets_a_short_answer_and_no_actions(self, api, user, openai):
        route_as(openai, intent="general")
        openai.script["friendly assistant inside an email app"] = "Hello! How can I help with your email?"

        status, body = api.post("/ai/ask/", {"query": "hi there"})

        assert status == 200
        assert body["answer"] == "Hello! How can I help with your email?"
        assert body["actions"] == [] and body["sources"] == []

    def test_an_off_topic_question_is_declined_politely(self, api, user, openai):
        route_as(openai, intent="off_topic")
        openai.script["email-only assistant"] = "I only help with email — want me to check your inbox?"

        status, body = api.post("/ai/ask/", {"query": "what is the weather"})

        assert status == 200 and "only help with email" in body["answer"]

    def test_an_empty_question_is_rejected(self, api, user):
        assert api.post("/ai/ask/", {"query": "   "})[0] == 400

    def test_the_question_requires_a_login(self, api):
        api.token = None
        assert api.post("/ai/ask/", {"query": "hello"})[0] == 401


class TestRetrieval:
    def test_recent_mail_is_offered_as_context_and_cited(self, api, conversation, openai):
        route_as(openai)
        openai.script["assistant with access to the user's mailbox"] = "You have three recent emails."

        status, body = api.post("/ai/ask/", {"query": "what came in recently?"})

        assert status == 200 and body["answer"] == "You have three recent emails."
        assert {source["subject"] for source in body["sources"]} == {"Budget review", "Daily digest"}

    def test_the_prompt_contains_the_email_bodies_and_thread(self, api, conversation, openai):
        route_as(openai)
        api.post("/ai/ask/", {"query": "summarise"})

        prompt = next(call["system"] for call in reversed(openai.calls) if "EMAIL CONTEXT" in call["system"])
        assert "ebike budget" in prompt
        assert "Friday works for me." in prompt, "replies belong in the context"
        assert conversation["<proj@x>"] in prompt, "ids must be present so actions can target them"

    def test_search_mode_uses_semantic_search(self, api, conversation, openai, cohere):
        route_as(openai, mode="search", limit=5)
        openai.script["assistant with access to the user's mailbox"] = "The budget email is from Alice."

        status, body = api.post("/ai/ask/", {"query": "ebike budget"})

        assert status == 200
        assert any(source["subject"] == "Budget review" for source in body["sources"])
        assert cohere.calls, "the reranker should have been consulted"

    def test_an_empty_period_is_reported_without_asking_the_model(self, api, conversation, openai):
        route_as(openai, period_label="last_year",
                 date_from="2001-01-01T00:00:00Z", date_to="2001-12-31T00:00:00Z")

        status, body = api.post("/ai/ask/", {"query": "what did I get in 2001?"})

        assert status == 200 and body["answer"] == "You have no emails for last year."
        assert body["actions"] == []

    def test_unread_and_attachment_filters_are_honoured(self, api, conversation, openai):
        email_metadata_col().update_many({}, {"$set": {"read": True}})
        email_metadata_col().update_one({"message_id": "<other@x>"}, {"$set": {"read": False}})
        route_as(openai, unread=True)

        status, body = api.post("/ai/ask/", {"query": "anything unread?"})

        assert {source["subject"] for source in body["sources"]} == {"Daily digest"}

    def test_one_user_never_sees_another_users_mail(self, api, conversation, openai, client):
        from .conftest import ApiClient

        other = ApiClient(client)
        other.login(email="intruder@example.com")
        route_as(openai)

        status, body = other.post("/ai/ask/", {"query": "show me everything"})

        assert status == 200 and body["sources"] == []


class TestActions:
    def test_a_proposed_action_is_returned_for_approval(self, api, conversation, openai):
        route_as(openai)
        email_id = conversation["<proj@x>"]
        openai.script["assistant with access to the user's mailbox"] = (
            "I'll mark it read.\n```actions\n"
            f'[{{"type": "mark_read", "email_id": "{email_id}", "label": "Mark read"}}]\n```'
        )

        status, body = api.post("/ai/ask/", {"query": "mark the budget email read"})

        assert status == 200
        assert body["answer"] == "I'll mark it read.", "the action block is stripped from the reply"
        assert len(body["actions"]) == 1
        action = body["actions"][0]
        assert action["type"] == "mark_read" and action["requires_approval"] is True
        assert action["status"] == "awaiting_approval" and action["id"]

    def test_unknown_action_types_are_discarded(self, api, conversation, openai):
        route_as(openai)
        openai.script["assistant with access to the user's mailbox"] = (
            'Sure.\n```actions\n[{"type": "launch_missiles"}, {"type": "mark_all_read"}]\n```')

        body = api.post("/ai/ask/", {"query": "do it"})[1]

        assert [action["type"] for action in body["actions"]] == ["mark_all_read"]

    def test_a_malformed_action_block_does_not_break_the_answer(self, api, conversation, openai):
        route_as(openai)
        openai.script["assistant with access to the user's mailbox"] = "Done.\n```actions\n{not json\n```"

        status, body = api.post("/ai/ask/", {"query": "do it"})

        assert status == 200 and body["answer"] == "Done." and body["actions"] == []

    def test_a_whole_inbox_request_loads_no_individual_emails(self, api, conversation, openai):
        route_as(openai, bulk_action=True)
        openai.script["assistant with access to the user's mailbox"] = (
            'Marking everything read.\n```actions\n[{"type": "mark_all_read"}]\n```')

        body = api.post("/ai/ask/", {"query": "mark everything read"})[1]

        assert body["sources"] == []
        assert [action["type"] for action in body["actions"]] == ["mark_all_read"]


class TestPerEmailFeatures:
    def test_a_question_about_one_email_uses_only_that_email(self, api, conversation, openai):
        openai.script["email assistant. The user is reading"] = "Alice asks about the ebike budget."

        status, body = api.post(f"/ai/ask/{conversation['<proj@x>']}/", {"query": "what does she want?"})

        assert status == 200 and body["answer"] == "Alice asks about the ebike budget."
        assert body["sources"] == [{"email_id": conversation["<proj@x>"], "subject": "Budget review"}]

    def test_asking_about_a_missing_email_is_a_404(self, api, user):
        assert api.post("/ai/ask/nope/", {"query": "hi"})[0] == 404

    def test_instant_replies_are_returned_with_ids(self, api, conversation, openai):
        openai.script["3 short alternative replies"] = json.dumps([
            {"label": "Accept", "tone": "positive", "text": "Friday works."},
            {"label": "Decline", "tone": "negative", "text": "Sorry, I can't."},
        ])

        status, body = api.get(f"/ai/instant-replies/{conversation['<proj@x>']}/")

        assert status == 200 and [reply["id"] for reply in body] == ["ir-0", "ir-1"]
        assert body[0]["text"] == "Friday works."

    def test_malformed_reply_suggestions_yield_an_empty_list(self, api, conversation, openai):
        openai.script["3 short alternative replies"] = "not json at all"
        status, body = api.get(f"/ai/instant-replies/{conversation['<proj@x>']}/")
        assert status == 200 and body == []

    def test_a_short_thread_is_not_summarised(self, api, conversation):
        status, body = api.get(f"/ai/thread-summary/{conversation['<other@x>']}/")
        assert status == 200 and body["summary"] is None and body["reason"] == "too_short"

    def test_a_long_thread_is_summarised_then_cached(self, api, mailbox, inbox, synced, openai):
        inbox("<root@x>", subject="Launch", minutes_ago=40)
        for index in range(2):
            inbox(f"<r{index}@x>", subject="Re: Launch", body=f"Update {index}",
                  minutes_ago=30 - index * 5, in_reply_to="<root@x>")
        synced()
        email_id = str(email_metadata_col().find_one({})["_id"])
        openai.script["Summarise this email conversation"] = "Thread: Launch (3 messages)\n• All agreed"

        status, first = api.get(f"/ai/thread-summary/{email_id}/")
        assert status == 200 and first["cached"] is False and "All agreed" in first["summary"]

        before = len(openai.calls)
        status, second = api.get(f"/ai/thread-summary/{email_id}/")
        assert second["cached"] is True and len(openai.calls) == before, "a cached summary must not call the model"

    def test_a_new_reply_invalidates_a_cached_summary(self, api, mailbox, inbox, synced, openai):
        inbox("<root@x>", subject="Launch", minutes_ago=40)
        for index in range(2):
            inbox(f"<r{index}@x>", minutes_ago=30 - index, in_reply_to="<root@x>")
        synced()
        email_id = str(email_metadata_col().find_one({})["_id"])
        openai.script["Summarise this email conversation"] = "First summary"
        api.get(f"/ai/thread-summary/{email_id}/")

        inbox("<r9@x>", body="One more thing", minutes_ago=1, in_reply_to="<root@x>")
        synced(initial_sync=None)
        openai.script["Summarise this email conversation"] = "Second summary"

        status, body = api.get(f"/ai/thread-summary/{email_id}/")
        assert body["summary"] == "Second summary" and body["cached"] is False


class TestInboxFilter:
    def test_a_request_is_turned_into_filters_the_listing_understands(self, api, conversation, openai):
        openai.script["search box into filters"] = json.dumps({
            "participants": ["alice"], "participants_match": "any",
            "summary": "From Alice", "response": "Showing emails involving Alice.",
        })

        status, body = api.post("/ai/inbox-filter/", {"query": "emails with alice"})

        assert status == 200
        assert body["filters"] == {"participants": ["alice"], "participants_match": "any"}
        assert body["summary"] == "From Alice" and body["response"]

        status, listing = api.get("/emails/", participants="alice", participants_match="any")
        assert listing["total"] == 1

    def test_a_conversational_question_returns_no_filters(self, api, user, openai):
        openai.script["search box into filters"] = json.dumps(
            {"summary": "", "response": "BCC hides recipients from each other."})

        status, body = api.post("/ai/inbox-filter/", {"query": "what does bcc mean?"})

        assert status == 200 and body["filters"] == {} and body["summary"] == ""
        assert "BCC" in body["response"]

    def test_nonsense_from_the_model_still_produces_a_usable_answer(self, api, user, openai):
        openai.script["search box into filters"] = "{}"

        status, body = api.post("/ai/inbox-filter/", {"query": "???"})

        assert status == 200 and body["filters"] == {} and body["response"]

    def test_invalid_dates_and_duplicate_keywords_are_dropped(self, api, user, openai):
        openai.script["search box into filters"] = json.dumps({
            "date_from": "not-a-date", "keywords": "alice", "participants": ["Alice"],
            "unread_only": True, "read_only": True, "summary": "x", "response": "y",
        })

        filters = api.post("/ai/inbox-filter/", {"query": "alice unread"})[1]["filters"]

        assert "date_from" not in filters
        assert "keywords" not in filters, "a participant must not be duplicated as a keyword"
        assert filters["unread_only"] is True and "read_only" not in filters

    def test_an_empty_query_is_rejected(self, api, user):
        assert api.post("/ai/inbox-filter/", {"query": ""})[0] == 400


def test_suggested_questions_are_available(api, user):
    status, body = api.get("/ai/suggested-questions/")
    assert status == 200 and len(body) >= 3
