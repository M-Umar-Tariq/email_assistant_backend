"""Folder query building — the rules behind every listing, count and filter."""

from datetime import datetime, timedelta, timezone

import pytest

from api.controllers.mail.queries import (
    ARCHIVED,
    INBOX,
    SENT,
    SPAM,
    TRASHED,
    folder_query,
    received,
    scope,
)
from database.db import email_metadata_col

NOW = datetime(2026, 5, 1, 12, 0, tzinfo=timezone.utc)
USER = "user-1"
MAILBOX = "mb-1"


def store(**overrides):
    email_id = overrides.pop("_id", f"e{email_metadata_col().count_documents({}) + 1}")
    doc = {
        "_id": email_id,
        "message_id": f"<{email_id}@example.com>",
        "user_id": USER,
        "mailbox_id": MAILBOX,
        "state": INBOX,
        "starred": False,
        "read": False,
        "snoozed_until": None,
        "date": NOW,
        "original_date": NOW,
    }
    doc.update(overrides)
    email_metadata_col().insert_one(doc)
    return doc["_id"]


def ids_in(folder, mailbox_id=MAILBOX):
    return {doc["_id"] for doc in email_metadata_col().find(folder_query(USER, folder, mailbox_id, NOW), {"_id": 1})}


@pytest.fixture
def population():
    return {
        "inbox": store(_id="inbox"),
        "sent": store(_id="sent", state=SENT),
        "archived": store(_id="archived", state=ARCHIVED),
        "trashed": store(_id="trashed", state=TRASHED),
        "spam": store(_id="spam", state=SPAM),
        "starred": store(_id="starred", starred=True),
        "starred_trashed": store(_id="starred_trashed", starred=True, state=TRASHED),
        "snoozed": store(_id="snoozed", snoozed_until=NOW + timedelta(hours=2)),
        "unsnoozed": store(_id="unsnoozed", snoozed_until=NOW - timedelta(hours=2)),
    }


def test_each_email_appears_in_exactly_one_primary_folder(population):
    primary = {"inbox": ids_in("inbox"), "sent": ids_in("sent"), "trash": ids_in("trash"),
               "spam": ids_in("spam"), "archive": ids_in("archive")}
    seen: list[str] = []
    for members in primary.values():
        seen.extend(members)
    assert len(seen) == len(set(seen)), "an email showed up in two folders at once"
    assert set(seen) == set(population.values()) - {"snoozed"}


def test_inbox_excludes_other_states_and_snoozed_mail(population):
    assert ids_in("inbox") == {"inbox", "starred", "unsnoozed"}


def test_trash_and_spam_are_separate(population):
    assert ids_in("trash") == {"trashed", "starred_trashed"}
    assert ids_in("spam") == {"spam"}


def test_star_folder_spans_folders_but_hides_deleted_mail(population):
    assert ids_in("star") == {"starred"}


def test_snoozed_folder_only_holds_mail_still_hidden(population):
    assert ids_in("snoozed") == {"snoozed"}


def test_unknown_folder_names_fall_back_to_the_inbox(population):
    assert ids_in("not-a-folder") == ids_in("inbox")


def test_mailbox_filter_narrows_results(population):
    store(_id="other-mailbox", mailbox_id="mb-2")
    assert "other-mailbox" not in ids_in("inbox")
    assert "other-mailbox" in ids_in("inbox", mailbox_id=None)


def test_scope_and_received_helpers(population):
    everything = {doc["_id"] for doc in email_metadata_col().find(scope(USER), {"_id": 1})}
    assert everything == set(population.values())
    arrived = {doc["_id"] for doc in email_metadata_col().find(received(USER), {"_id": 1})}
    assert "sent" not in arrived and "inbox" in arrived
