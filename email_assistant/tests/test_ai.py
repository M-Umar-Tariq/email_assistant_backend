"""The assistant: routing, retrieval, per-email questions, summaries and inbox filters."""

import json

import pytest

from database.db import email_metadata_col
from .prompt_match import (
    DRAFT,
    EMAIL_IMAGES,
    EMAIL_QNA,
    GENERAL,
    INSTANT_REPLIES,
    MAILBOX,
    OFF_TOPIC,
    ROUTER,
    THREAD_SUMMARY,
)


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
    openai.script[ROUTER] = json.dumps(payload)


class TestRouting:
    def test_a_greeting_gets_a_short_answer_and_no_actions(self, api, user, openai):
        route_as(openai, intent="general")
        openai.script[GENERAL] = "Hello! How can I help with your email?"

        status, body = api.post("/assistant/ask/", {"query": "hi there"})

        assert status == 200
        assert body["answer"] == "Hello! How can I help with your email?"
        assert body["actions"] == [] and body["sources"] == []

    def test_an_off_topic_question_is_declined_politely(self, api, user, openai):
        route_as(openai, intent="off_topic")
        openai.script[OFF_TOPIC] = "I only help with email — want me to check your inbox?"

        status, body = api.post("/assistant/ask/", {"query": "what is the weather"})

        assert status == 200 and "only help with email" in body["answer"]

    def test_an_empty_question_is_rejected(self, api, user):
        assert api.post("/assistant/ask/", {"query": "   "})[0] == 400

    def test_the_question_requires_a_login(self, api):
        api.token = None
        assert api.post("/assistant/ask/", {"query": "hello"})[0] == 401


class TestRetrieval:
    def test_recent_mail_is_offered_as_context_and_cited(self, api, conversation, openai):
        route_as(openai)
        openai.script[MAILBOX] = "You have three recent emails."

        status, body = api.post("/assistant/ask/", {"query": "what came in recently?"})

        assert status == 200 and body["answer"] == "You have three recent emails."
        assert {source["subject"] for source in body["sources"]} == {"Budget review", "Daily digest"}

    def test_the_prompt_contains_the_email_bodies_and_thread(self, api, conversation, openai):
        route_as(openai)
        api.post("/assistant/ask/", {"query": "summarise"})

        prompt = next(call["system"] for call in reversed(openai.calls) if "EMAIL CONTEXT" in call["system"])
        assert "ebike budget" in prompt
        assert "Friday works for me." in prompt, "replies belong in the context"
        assert conversation["<proj@x>"] in prompt, "ids must be present so actions can target them"

    def test_search_mode_uses_semantic_search(self, api, conversation, openai, cohere):
        route_as(openai, mode="search", limit=5)
        openai.script[MAILBOX] = "The budget email is from Alice."

        status, body = api.post("/assistant/ask/", {"query": "ebike budget"})

        assert status == 200
        assert any(source["subject"] == "Budget review" for source in body["sources"])
        assert cohere.calls, "the reranker should have been consulted"

    def test_hybrid_search_finds_exact_invoice_ids_via_bm25(self, api, mailbox, inbox, synced, openai, cohere):
        inbox("<inv@x>", subject="Invoice details", body="Your invoice code is INV-99824.", minutes_ago=5)
        synced()

        route_as(openai, mode="search", limit=5)
        openai.script[MAILBOX] = "Found your invoice INV-99824."

        status, body = api.post("/assistant/ask/", {"query": "where is INV-99824?"})

        assert status == 200
        assert any(source["subject"] == "Invoice details" for source in body["sources"])
        assert cohere.calls, "the reranker should have been consulted"

    def test_an_empty_period_is_reported_without_asking_the_model(self, api, conversation, openai):
        route_as(openai, period_label="last_year",
                 date_from="2001-01-01T00:00:00Z", date_to="2001-12-31T00:00:00Z")

        status, body = api.post("/assistant/ask/", {"query": "what did I get in 2001?"})

        assert status == 200 and body["answer"] == "You have no emails for last year."
        assert body["actions"] == []

    def test_unread_and_attachment_filters_are_honoured(self, api, conversation, openai):
        email_metadata_col().update_many({}, {"$set": {"read": True}})
        email_metadata_col().update_one({"message_id": "<other@x>"}, {"$set": {"read": False}})
        route_as(openai, unread=True)

        status, body = api.post("/assistant/ask/", {"query": "anything unread?"})

        assert {source["subject"] for source in body["sources"]} == {"Daily digest"}

    def test_one_user_never_sees_another_users_mail(self, api, conversation, openai, client):
        from .conftest import ApiClient

        other = ApiClient(client)
        other.login(email="intruder@example.com")
        route_as(openai)

        status, body = other.post("/assistant/ask/", {"query": "show me everything"})

        assert status == 200 and body["sources"] == []


class TestActions:
    def test_a_proposed_action_is_returned_for_approval(self, api, conversation, openai):
        route_as(openai)
        email_id = conversation["<proj@x>"]
        openai.script[MAILBOX] = (
            "I'll mark it read.\n```actions\n"
            f'[{{"type": "mark_read", "email_id": "{email_id}", "label": "Mark read"}}]\n```'
        )

        status, body = api.post("/assistant/ask/", {"query": "mark the budget email read"})

        assert status == 200
        assert body["answer"] == "I'll mark it read.", "the action block is stripped from the reply"
        assert len(body["actions"]) == 1
        action = body["actions"][0]
        assert action["type"] == "mark_read" and action["requires_approval"] is True
        assert action["status"] == "awaiting_approval" and action["id"]

    def test_unknown_action_types_are_discarded(self, api, conversation, openai):
        route_as(openai)
        openai.script[MAILBOX] = (
            'Sure.\n```actions\n[{"type": "launch_missiles"}, {"type": "mark_all_read"}]\n```')

        body = api.post("/assistant/ask/", {"query": "do it"})[1]

        assert [action["type"] for action in body["actions"]] == ["mark_all_read"]

    def test_a_malformed_action_block_does_not_break_the_answer(self, api, conversation, openai):
        route_as(openai)
        openai.script[MAILBOX] = "Done.\n```actions\n{not json\n```"

        status, body = api.post("/assistant/ask/", {"query": "do it"})

        assert status == 200 and body["answer"] == "Done." and body["actions"] == []

    def test_a_whole_inbox_request_loads_no_individual_emails(self, api, conversation, openai):
        route_as(openai, bulk_action=True)
        openai.script[MAILBOX] = (
            'Marking everything read.\n```actions\n[{"type": "mark_all_read"}]\n```')

        body = api.post("/assistant/ask/", {"query": "mark everything read"})[1]

        assert body["sources"] == []
        assert [action["type"] for action in body["actions"]] == ["mark_all_read"]

    def test_native_openai_tool_calls_are_extracted_into_actions(self, api, conversation, openai):
        from types import SimpleNamespace
        route_as(openai)
        email_id = conversation["<proj@x>"]

        openai.tool_calls = [
            SimpleNamespace(
                id="call_123",
                function=SimpleNamespace(
                    name="mark_read",
                    arguments=json.dumps({"email_id": email_id, "label": "Mark budget read"}),
                ),
            )
        ]
        openai.script[MAILBOX] = "I will mark the budget email as read."

        try:
            status, body = api.post("/assistant/ask/", {"query": "mark the budget email read"})
            assert status == 200
            assert body["answer"] == "I will mark the budget email as read."
            assert len(body["actions"]) == 1
            action = body["actions"][0]
            assert action["type"] == "mark_read"
            assert action["email_id"] == email_id
            assert action["status"] == "awaiting_approval"
            assert action["requires_approval"] is True

            # Verify tools were sent to OpenAI
            call = next(c for c in reversed(openai.calls) if MAILBOX in c["system"])
            assert call["tools"] is not None
            tool_names = [t["function"]["name"] for t in call["tools"]]
            assert "mark_read" in tool_names
            assert "send_email" in tool_names
        finally:
            openai.tool_calls = None


class TestPerEmailFeatures:
    def test_a_question_about_one_email_uses_only_that_email(self, api, conversation, openai):
        openai.script[EMAIL_QNA] = "Alice asks about the ebike budget."

        status, body = api.post(f"/assistant/email/{conversation['<proj@x>']}/", {"query": "what does she want?"})

        assert status == 200 and body["answer"] == "Alice asks about the ebike budget."
        assert body["sources"] == [{"email_id": conversation["<proj@x>"], "subject": "Budget review"}]

    def test_ask_about_email_with_images_uses_flagship_model(self, api, mailbox, inbox, synced, openai):
        from database.db import email_bodies_col

        inbox("<img_email@x>", sender="Designer <designer@studio.com>", subject="Logo draft",
              body="Please see design below", minutes_ago=10)
        synced()
        email_id = str(email_metadata_col().find_one({"message_id": "<img_email@x>"})["_id"])

        # Insert HTML containing an image tag
        email_bodies_col().insert_one({
            "email_id": email_id,
            "message_id": "<img_email@x>",
            "html": '<p>Check logo</p><img src="https://images.example.com/logo.png" />'
        })

        openai.script[EMAIL_IMAGES] = "The logo looks great with the blue tone."

        status, body = api.post(f"/assistant/email/{email_id}/", {"query": "how is the logo?"})
        assert status == 200
        assert "logo looks great" in body["answer"]

        # Verify chat_with_images ran with flagship model
        img_call = next(c for c in reversed(openai.calls) if EMAIL_IMAGES in c["system"])
        assert img_call["model"] == "gpt-4o"

    def test_asking_about_a_missing_email_is_a_404(self, api, user):
        assert api.post("/assistant/email/nope/", {"query": "hi"})[0] == 404

    def test_instant_replies_are_returned_with_ids(self, api, conversation, openai):
        openai.script[INSTANT_REPLIES] = json.dumps([
            {"label": "Accept", "tone": "positive", "text": "Friday works."},
            {"label": "Decline", "tone": "negative", "text": "Sorry, I can't."},
        ])

        status, body = api.get(f"/assistant/replies/{conversation['<proj@x>']}/")

        assert status == 200 and [reply["id"] for reply in body] == ["ir-0", "ir-1"]
        assert body[0]["text"] == "Friday works."

    def test_malformed_reply_suggestions_yield_an_empty_list(self, api, conversation, openai):
        openai.script[INSTANT_REPLIES] = "not json at all"
        status, body = api.get(f"/assistant/replies/{conversation['<proj@x>']}/")
        assert status == 200 and body == []

    def test_a_short_thread_is_not_summarised(self, api, conversation):
        email_id = conversation["<other@x>"]
        email_metadata_col().update_one(
            {"message_id": "<other@x>"},
            {"$set": {"body_text": "", "preview": ""}},
        )
        status, body = api.get(f"/assistant/summary/{email_id}/")
        assert status == 200 and body["summary"] is None and body["reason"] == "too_short"

    def test_long_headers_without_body_still_count_as_too_short(self, api, conversation):
        email_id = conversation["<other@x>"]
        email_metadata_col().update_one(
            {"message_id": "<other@x>"},
            {
                "$set": {
                    "body_text": "",
                    "preview": "",
                    "attachment_text": "",
                    "subject": "x" * 200,
                },
            },
        )
        status, body = api.get(f"/assistant/summary/{email_id}/")
        assert status == 200 and body["summary"] is None and body["reason"] == "too_short"

    def test_attachment_only_email_can_be_summarised(self, api, conversation, openai):
        openai.script[THREAD_SUMMARY] = "Attachment digest with quarterly figures."
        email_metadata_col().update_one(
            {"message_id": "<other@x>"},
            {
                "$set": {
                    "body_text": "",
                    "preview": "",
                    "attachment_text": "Quarterly revenue and forecast details for the team.",
                },
            },
        )
        status, body = api.get(f"/assistant/summary/{conversation['<other@x>']}/")
        assert status == 200 and body.get("reason") is None
        assert "quarterly" in body["summary"].lower()

    def test_a_short_attachment_is_too_short(self, api, conversation):
        email_metadata_col().update_one(
            {"message_id": "<other@x>"},
            {"$set": {"body_text": "", "preview": "", "attachment_text": "tiny"}},
        )
        status, body = api.get(f"/assistant/summary/{conversation['<other@x>']}/")
        assert status == 200 and body["summary"] is None and body["reason"] == "too_short"

    def test_a_single_email_with_content_can_be_summarised(self, api, conversation, openai):
        openai.script[THREAD_SUMMARY] = "Digest: daily newsletter round-up."
        status, body = api.get(f"/assistant/summary/{conversation['<other@x>']}/")
        assert status == 200 and body.get("reason") is None and "newsletter" in body["summary"].lower()

    def test_a_long_thread_is_summarised_then_cached(self, api, mailbox, inbox, synced, openai):
        inbox("<root@x>", subject="Launch", minutes_ago=40)
        for index in range(2):
            inbox(f"<r{index}@x>", subject="Re: Launch", body=f"Update {index}",
                  minutes_ago=30 - index * 5, in_reply_to="<root@x>")
        synced()
        email_id = str(email_metadata_col().find_one({})["_id"])
        openai.script[THREAD_SUMMARY] = "Thread: Launch (3 messages)\n• All agreed"

        status, first = api.get(f"/assistant/summary/{email_id}/")
        assert status == 200 and first["cached"] is False and "All agreed" in first["summary"]

        before = len(openai.calls)
        status, second = api.get(f"/assistant/summary/{email_id}/")
        assert second["cached"] is True and len(openai.calls) == before, "a cached summary must not call the model"

    def test_a_new_reply_invalidates_a_cached_summary(self, api, mailbox, inbox, synced, openai):
        inbox("<root@x>", subject="Launch", minutes_ago=40)
        for index in range(2):
            inbox(f"<r{index}@x>", minutes_ago=30 - index, in_reply_to="<root@x>")
        synced()
        email_id = str(email_metadata_col().find_one({})["_id"])
        openai.script[THREAD_SUMMARY] = "First summary"
        api.get(f"/assistant/summary/{email_id}/")

        inbox("<r9@x>", body="One more thing", minutes_ago=1, in_reply_to="<root@x>")
        synced(initial_sync=None)
        openai.script[THREAD_SUMMARY] = "Second summary"

        status, body = api.get(f"/assistant/summary/{email_id}/")
        assert body["summary"] == "Second summary" and body["cached"] is False


def test_suggested_questions_are_available(api, user):
    status, body = api.get("/assistant/questions/")
    assert status == 200 and len(body) >= 3


class TestStreamingResponses:
    def test_assistant_ask_stream_yields_sse_events(self, api, conversation, openai):
        route_as(openai)
        openai.script[MAILBOX] = "Here are your emails."

        status, body = api.post("/assistant/stream/", {"query": "what came in?"})

        assert status == 200
        assert "event: sources" in body
        assert "event: delta" in body
        assert "event: done" in body
        assert "Here are your emails." in body

    def test_assistant_ask_supports_stream_flag_in_body(self, api, conversation, openai):
        route_as(openai)
        openai.script[MAILBOX] = "Streaming answer."

        status, body = api.post("/assistant/ask/", {"query": "what came in?", "stream": True})

        assert status == 200
        assert "event: delta" in body
        assert "event: done" in body
        assert "Streaming answer." in body

    def test_composer_generate_stream_yields_tokens(self, api, user, openai):
        openai.script[DRAFT] = "Dear team, please find the project notes."

        status, body = api.post("/compose/stream/", {"context": "send update"})

        assert status == 200
        assert "event: delta" in body
        assert "event: done" in body
        assert "Dear team" in body


class TestDynamicModelTiering:
    def test_routing_uses_fast_model(self, api, conversation, openai):
        route_as(openai)
        api.post("/assistant/ask/", {"query": "hello"})

        router_call = next(call for call in openai.calls if ROUTER in call["system"])
        assert router_call["model"] == "gpt-4o-mini"

    def test_draft_generation_uses_flagship_model(self, api, user, openai):
        openai.script[DRAFT] = "Draft text."
        api.post("/compose/generate/", {"context": "test"})

        draft_call = next(
            call for call in reversed(openai.calls)
            if "writing natural, effective emails" in call["system"]
        )
        assert draft_call["model"] == "gpt-4o"


class TestSmartHeuristicPreFiltering:
    def test_heuristic_identifies_automated_emails(self):
        from api.controllers.mailboxes.enrich import _heuristic_priority

        # No-reply sender
        assert _heuristic_priority({"from_email": "noreply@service.com", "subject": "Welcome"}) == "low"
        # OTP / Auth
        assert _heuristic_priority({"from_email": "auth@bank.com", "subject": "Your verification code: 5931"}) == "low"
        # Receipts
        assert _heuristic_priority({"from_email": "orders@store.com", "subject": "Receipt for your order #9921"}) == "low"
        # Human business email -> defer to LLM
        assert _heuristic_priority({"from_email": "sarah@client.com", "subject": "Project milestone review"}) is None

    def test_meeting_signals_filtering(self):
        from api.controllers.mailboxes.enrich import _has_meeting_signals

        # Has calendar text
        assert _has_meeting_signals({}, "BEGIN:VCALENDAR...") is True
        # Has meeting keywords
        assert _has_meeting_signals({"subject": "Zoom sync tomorrow at 2pm"}, "") is True
        # Plain newsletter/receipt with no meeting keywords
        assert _has_meeting_signals({"subject": "Weekly grocery deals", "body_text": "Apples on sale"}, "") is False


class TestFollowUpTracker:
    def test_get_follow_ups_identifies_unanswered_questions(self, api, mailbox, inbox, synced):
        # 4 days ago email with question
        inbox("<urgent_query@x>", sender="Boss <boss@corp.com>", subject="Budget approval needed?",
              body="Could you let me know if we can sign off on this today?", minutes_ago=60 * 24 * 4)
        # 1 day ago (too recent for 3 days filter)
        inbox("<recent_query@x>", sender="Peer <peer@corp.com>", subject="Coffee?",
              body="Want coffee?", minutes_ago=60 * 2)
        synced()

        status, body = api.get("/assistant/followups/?days=3")
        assert status == 200
        assert body["count"] == 1
        item = body["follow_ups"][0]
        assert item["subject"] == "Budget approval needed?"
        assert item["days_waiting"] >= 3
        assert "sign off" in item["snippet"] or "approval needed" in item["snippet"]


class TestDeepAttachmentAnalysis:
    def test_markdown_table_formatting(self):
        from api.controllers.mail.attachment_text import _format_markdown_table

        rows = [
            ["Item", "Quantity", "Price"],
            ["Consulting", "10", "$1500"],
        ]
        table = _format_markdown_table(rows)
        assert "| Item | Quantity | Price |" in table
        assert "| --- | --- | --- |" in table
        assert "| Consulting | 10 | $1500 |" in table

    def test_extract_text_with_extension_fallback(self):
        from api.controllers.mail.attachment_text import extract_text

        # Unknown/generic content-type with .txt extension fallback
        data = b"Invoice 9081 - Total due $450"
        text = extract_text("application/octet-stream", data, filename="invoice.txt")
        assert "Invoice 9081" in text

    def test_docx_table_extraction(self):
        import io
        from docx import Document
        from api.controllers.mail.attachment_text import _docx

        doc = Document()
        doc.add_paragraph("Summary of terms:")
        table = doc.add_table(rows=2, cols=2)
        table.cell(0, 0).text = "Term"
        table.cell(0, 1).text = "Value"
        table.cell(1, 0).text = "Rate"
        table.cell(1, 1).text = "$85/hr"

        buffer = io.BytesIO()
        doc.save(buffer)
        docx_bytes = buffer.getvalue()

        extracted = _docx(docx_bytes)
        assert "Summary of terms:" in extracted
        assert "[Table 1]" in extracted
        assert "Term" in extracted and "$85/hr" in extracted
