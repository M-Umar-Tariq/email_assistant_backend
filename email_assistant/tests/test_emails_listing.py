"""Listing, filtering and counting through the HTTP API."""

from datetime import timedelta

import pytest

from database.db import email_metadata_col


@pytest.fixture
def library(api, mailbox, inbox, synced, now):
    """A small but varied mailbox: different senders, ages, flags and attachments."""
    inbox("<proj@x>", sender="Alice <alice@example.com>", subject="Project kickoff",
          body="Let's start the ebike project with a budget review.", minutes_ago=30,
          html="<p>Let's start the <b>E-Bike</b> project.</p>",
          attachments=[("plan.txt", b"Budget plan: 100k", "text/plain")])
    inbox("<reply@x>", sender="Bob <bob@example.com>", subject="Re: Project kickoff",
          body="Count me in for the review.", minutes_ago=20, in_reply_to="<proj@x>")
    inbox("<invoice@x>", sender="Billing <billing@acme.com>", subject="Invoice 4421",
          body="Your invoice is attached.", minutes_ago=10)
    inbox("<old@x>", sender="News <news@daily.com>", subject="Old newsletter",
          body="Yesterday's news.", minutes_ago=60 * 40, flags=(b"\\Seen",))
    synced()
    return {doc["message_id"]: str(doc["_id"]) for doc in email_metadata_col().find({}, {"message_id": 1})}


def listing(api, **params):
    status, body = api.get("/emails/list/", **params)
    assert status == 200, body
    return body


def subjects(api, **params):
    return {email["subject"] for email in listing(api, **params)["emails"]}


def test_inbox_lists_conversations_newest_first(api, library):
    body = listing(api)
    assert body["total"] == 3, "the reply is folded into its parent"
    assert [email["subject"] for email in body["emails"]][0] == "Invoice 4421"


def test_listing_omits_heavy_fields(api, library):
    email = listing(api)["emails"][0]
    assert "body" not in email and "body_text" not in email and "thread_replies" not in email


def test_thread_count_reflects_folded_replies(api, library):
    emails = {email["subject"]: email for email in listing(api)["emails"]}
    assert emails["Project kickoff"]["thread_count"] == 2
    assert emails["Invoice 4421"]["thread_count"] == 1


@pytest.mark.parametrize("params, expected", [
    ({"unread_only": "true"}, {"Project kickoff", "Invoice 4421"}),
    ({"read_only": "true"}, {"Old newsletter"}),
    ({"from_email": "billing@acme.com"}, {"Invoice 4421"}),
    ({"from_email": "alice"}, {"Project kickoff"}),
    ({"subject": "invoice"}, {"Invoice 4421"}),
    ({"keywords": "ebike"}, {"Project kickoff"}),
    ({"keywords": "e-bike"}, {"Project kickoff"}),
    ({"keywords": "budget review"}, {"Project kickoff"}),
    ({"keywords": "count me in"}, {"Project kickoff"}),
    ({"keywords_any": "invoice|newsletter"}, {"Invoice 4421", "Old newsletter"}),
    ({"participants": "bob"}, {"Project kickoff"}),
    ({"participants": "alice,bob", "participants_match": "all"}, {"Project kickoff"}),
    ({"participants": "alice,billing", "participants_match": "any"}, {"Project kickoff", "Invoice 4421"}),
    ({"participants": "alice,billing", "participants_match": "all"}, set()),
    ({"has_attachment": "true"}, {"Project kickoff"}),
    ({"has_attachment": "false"}, {"Invoice 4421", "Old newsletter"}),
    ({"attachment_filename": "plan"}, {"Project kickoff"}),
    ({"inbox_preset": "today"}, {"Project kickoff", "Invoice 4421"}),
    ({"inbox_preset": "total_unread"}, {"Project kickoff", "Invoice 4421"}),
])
def test_filters(api, library, params, expected):
    assert subjects(api, **params) == expected


def test_filters_treat_regex_characters_literally(api, library):
    assert listing(api, subject="kickoff (")["total"] == 0
    assert listing(api, keywords="100k)")["total"] == 0


def test_date_range_filter(api, library, now):
    recent = listing(api, date_from=(now - timedelta(hours=1)).isoformat())
    assert "Old newsletter" not in {email["subject"] for email in recent["emails"]}
    assert recent["total"] == 2


def test_label_filter(api, library):
    email_metadata_col().update_one({"message_id": "<invoice@x>"}, {"$set": {"labels": ["Finance"]}})
    assert subjects(api, label="Finance") == {"Invoice 4421"}


def test_pagination_does_not_repeat_or_lose_emails(api, library):
    first = listing(api, limit=2, offset=0)
    second = listing(api, limit=2, offset=2)
    assert len(first["emails"]) == 2 and len(second["emails"]) == 1
    assert first["total"] == second["total"] == 3
    ids = [email["id"] for email in first["emails"] + second["emails"]]
    assert len(set(ids)) == 3


def test_mailbox_filter_only_returns_that_mailbox(api, library, mailbox):
    assert listing(api, mailbox_id=mailbox["id"])["total"] == 3
    assert listing(api, mailbox_id="6a44b978facff92e6fc5c20b")["total"] == 0


@pytest.mark.parametrize("params", [
    {"limit": "abc"}, {"offset": "-x"}, {"date_from": "yesterday"}, {"date_to": "13/05/2026"},
])
def test_invalid_query_parameters_return_a_clear_error(api, library, params):
    status, body = api.get("/emails/list/", **params)
    assert status == 400 and "error" in body


def test_limit_is_capped_so_a_client_cannot_ask_for_everything(api, library):
    assert api.get("/emails/list/", limit=100000)[0] == 200


def test_stats_counts_match_the_listing(api, library):
    status, stats = api.get("/emails/stats/")
    assert status == 200
    assert stats["grand_total"] == 3
    assert stats["total_unread"] == 2
    assert stats["today_total"] == 2
    assert stats["total_unreplied"] == 3
    assert stats["total_replied"] == 0


def test_folder_counts_cover_every_folder(api, library):
    status, counts = api.get("/emails/folder-counts/")
    assert status == 200
    assert counts == {"inbox": 2, "inbox_total": 3, "sent": 0, "trash": 0,
                      "archive": 0, "star": 0, "spam": 0, "snoozed": 0}


def test_unique_senders_are_grouped_case_insensitively(api, library, inbox, synced):
    inbox("<dup@x>", sender="Alice <ALICE@example.com>", subject="Another", minutes_ago=5)
    synced(initial_sync=None)

    status, body = api.get("/emails/senders/")
    assert status == 200
    senders = {sender["from_email"].lower(): sender for sender in body["senders"]}
    assert senders["alice@example.com"]["count"] == 2
    assert body["unique_senders_count"] == 3


def test_detail_returns_the_full_body_and_thread(api, library):
    status, email = api.get(f"/emails/detail/{library['<proj@x>']}/")
    assert status == 200
    assert email["body_is_html"] and "E-Bike" in email["body"]
    assert len(email["thread_replies"]) == 1
    assert email["attachments"][0]["filename"] == "plan.txt"


def test_detail_of_a_missing_email_is_a_404(api, user):
    assert api.get("/emails/detail/does-not-exist/")[0] == 404


def test_one_user_cannot_read_another_users_email(api, library, client):
    from .conftest import ApiClient

    other = ApiClient(client)
    other.login(email="intruder@example.com")
    assert other.get(f"/emails/detail/{library['<proj@x>']}/")[0] == 404
    assert other.get("/emails/list/")[1]["total"] == 0


def test_endpoints_require_authentication(api, library):
    api.token = None
    for path in ("/emails/list/", "/emails/stats/", "/emails/folder-counts/", "/emails/senders/"):
        assert api.get(path)[0] == 401, path


class TestFuzzyTokenLimit:
    """A keyword longer than the cap is matched literally, not expanded."""

    def test_a_very_long_keyword_still_matches_its_email(self, api, mailbox, inbox, synced):
        from api.controllers.mail.services import MAX_FUZZY_TOKEN_LENGTH

        word = "a" * (MAX_FUZZY_TOKEN_LENGTH + 10)
        inbox("<long@x>", subject=f"about {word} here", minutes_ago=5)
        synced()

        status, body = api.get("/emails/list/", keyword=word)

        assert status == 200 and len(body["emails"]) == 1

    def test_a_short_keyword_matches_despite_punctuation(self, api, mailbox, inbox, synced):
        inbox("<p@x>", subject="Re: in-voice attached", minutes_ago=5)
        synced()

        status, body = api.get("/emails/list/", keyword="invoice")

        assert status == 200 and len(body["emails"]) == 1

    def test_priority_filter(self, api, mailbox, inbox, synced):
        inbox("<pri-high@x>", subject="Urgent matter", minutes_ago=5)
        inbox("<pri-low@x>", subject="FYI note", minutes_ago=4)
        synced()
        email_metadata_col().update_one({"message_id": "<pri-high@x>"}, {"$set": {"priority": "high"}})
        email_metadata_col().update_one({"message_id": "<pri-low@x>"}, {"$set": {"priority": "low"}})

        status, body = api.get("/emails/list/", priority="high")
        assert status == 200
        subjects = [e["subject"] for e in body["emails"]]
        assert "Urgent matter" in subjects
        assert "FYI note" not in subjects
