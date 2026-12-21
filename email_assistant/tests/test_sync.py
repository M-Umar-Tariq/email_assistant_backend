"""IMAP synchronisation: importing, threading, flags, folder moves and deletions."""

from datetime import datetime, timedelta, timezone

import pytest

from api.controllers.mail import bodies
from api.controllers.mail.queries import ARCHIVED, INBOX, TRASHED
from api.controllers.mailboxes import imap, sync
from api.controllers.mailboxes.sync import FETCH_BATCH, FETCH_BATCH_BYTES
from database.db import deleted_messages_col, email_metadata_col, mailboxes_col

from .fakes import make_message


def emails_of(user_id):
    return list(email_metadata_col().find({"user_id": user_id}).sort("date", 1))


def test_imports_inbox_messages_with_their_content(api, mailbox, inbox, synced, user):
    inbox("<a@x>", subject="First", body="Body one")
    inbox("<b@x>", subject="Second", body="Body two", minutes_ago=1)

    result = synced()

    assert (result["synced"], result["total_fetched"], result["skipped"]) == (2, 2, 0)
    stored = emails_of(user["id"])
    assert [doc["subject"] for doc in stored] == ["First", "Second"]
    assert stored[0]["state"] == INBOX
    assert "Body one" in stored[0]["body_text"]
    assert stored[0]["imap_uid"] == 1


def test_second_sync_fetches_nothing_new(api, mailbox, inbox, synced):
    inbox("<a@x>")
    synced()
    again = synced(initial_sync=None)
    assert (again["synced"], again["total_fetched"]) == (0, 0)


def test_only_new_mode_skips_history_then_imports_fresh_mail(api, mailbox, inbox, synced):
    for i in range(3):
        inbox(f"<old{i}@x>", minutes_ago=100 + i)

    assert synced(initial_sync="only_new")["synced"] == 0

    inbox("<fresh@x>", minutes_ago=1)
    assert synced(initial_sync=None)["synced"] == 1


def test_last_n_mode_imports_only_the_newest_messages(api, mailbox, inbox, synced, user):
    for i in range(5):
        inbox(f"<m{i}@x>", subject=f"Message {i}", minutes_ago=50 - i)

    assert synced(initial_sync="last_n", limit=2)["synced"] == 2
    assert {doc["subject"] for doc in emails_of(user["id"])} == {"Message 3", "Message 4"}


def test_html_body_is_stored_outside_the_metadata_document(api, mailbox, inbox, synced, user):
    inbox("<h@x>", body="plain text", html="<p>rich <b>text</b></p>")
    synced()

    doc = emails_of(user["id"])[0]
    assert "body_html" not in doc, "HTML must not bloat the listing document"
    assert "rich" in bodies.html_by_message(doc["_id"])[doc["message_id"]]

    status, detail = api.get(f"/emails/{doc['_id']}/")
    assert status == 200
    assert detail["body_is_html"] is True and "rich" in detail["body"]


def test_attachments_are_stored_and_downloadable(api, mailbox, inbox, synced, user):
    inbox("<att@x>", attachments=[("report.txt", b"quarterly numbers", "text/plain")])
    synced()

    doc = emails_of(user["id"])[0]
    assert doc["has_attachment"] is True
    assert doc["attachments"][0]["filename"] == "report.txt"
    assert "quarterly numbers" in doc["attachment_text"]

    status, _ = api.get(f"/emails/{doc['_id']}/attachments/0/download/")
    assert status == 200


class TestThreading:
    def test_reply_joins_its_parent_instead_of_appearing_separately(self, api, mailbox, inbox, synced, user):
        inbox("<root@x>", subject="Project", body="Kick-off", minutes_ago=30)
        inbox("<reply@x>", sender="Bob <bob@example.com>", subject="Re: Project",
              body="Count me in", minutes_ago=10, in_reply_to="<root@x>")

        result = synced()

        assert (result["synced"], result["thread_replies_added"]) == (1, 1)
        doc = emails_of(user["id"])[0]
        assert len(doc["thread_replies"]) == 1
        assert doc["thread_replies"][0]["from_email"] == "bob@example.com"
        assert "<reply@x>" in doc["thread_message_ids"]

    def test_reply_arriving_later_reopens_the_conversation(self, api, mailbox, inbox, synced, user):
        inbox("<root@x>", subject="Project", minutes_ago=30)
        synced()
        api.patch(f"/emails/{emails_of(user['id'])[0]['_id']}/update/", {"read": True})

        inbox("<reply@x>", subject="Re: Project", body="Ping", minutes_ago=1, in_reply_to="<root@x>")
        assert synced(initial_sync=None)["thread_replies_added"] == 1

        doc = emails_of(user["id"])[0]
        assert doc["read"] is False, "a new reply should resurface the conversation"
        assert doc["state"] == INBOX

    def test_reply_to_a_reply_still_finds_the_conversation(self, api, mailbox, inbox, synced, user):
        inbox("<root@x>", minutes_ago=30)
        inbox("<r1@x>", in_reply_to="<root@x>", minutes_ago=20)
        inbox("<r2@x>", in_reply_to="<r1@x>", references="<root@x> <r1@x>", minutes_ago=10)

        synced()

        docs = emails_of(user["id"])
        assert len(docs) == 1
        assert len(docs[0]["thread_replies"]) == 2

    def test_own_reply_from_another_client_is_recorded_as_sent(self, api, mailbox, inbox, synced, user):
        inbox("<root@x>", minutes_ago=30)
        inbox("<mine@x>", sender="Me <me@example.com>", body="My answer",
              minutes_ago=5, in_reply_to="<root@x>")

        synced()

        doc = emails_of(user["id"])[0]
        assert len(doc["sent_replies"]) == 1 and not doc["thread_replies"]
        assert doc["replied_at"] and doc["reply_count"] == 1

    def test_the_same_reply_is_never_stored_twice(self, api, mailbox, inbox, synced, user, imap_server):
        inbox("<root@x>", minutes_ago=30)
        inbox("<reply@x>", in_reply_to="<root@x>", minutes_ago=10)
        synced()
        # Re-import the same messages, as happens when the server renumbers UIDs.
        imap_server.uidvalidity = 2
        synced(initial_sync="all")

        assert len(emails_of(user["id"])[0]["thread_replies"]) == 1


class TestFlagSynchronisation:
    def test_server_flags_are_applied_to_known_mail(self, api, mailbox, inbox, synced, user, imap_server):
        inbox("<a@x>")
        synced()
        email_id = emails_of(user["id"])[0]["_id"]
        # Clear the local grace period so inbound flags are not ignored.
        email_metadata_col().update_one({"_id": email_id}, {"$set": {"flags_pending_until": None}})

        imap_server.folders["INBOX"].messages[1][1].update({imap.SEEN, imap.FLAGGED})
        assert synced(initial_sync=None)["flags_updated"] == 1

        doc = email_metadata_col().find_one({"_id": email_id})
        assert doc["read"] is True and doc["starred"] is True

    def test_local_change_wins_while_it_is_being_pushed(self, api, mailbox, inbox, synced, user):
        inbox("<a@x>", flags=(imap.SEEN,))
        synced()
        email_id = emails_of(user["id"])[0]["_id"]

        api.patch(f"/emails/{email_id}/update/", {"read": False})
        synced(initial_sync=None)

        assert email_metadata_col().find_one({"_id": email_id})["read"] is False

    def test_answered_flag_marks_the_conversation_replied(self, api, mailbox, inbox, synced, user, imap_server):
        inbox("<a@x>")
        synced()
        imap_server.folders["INBOX"].messages[1][1].add(b"\\Answered")
        email_metadata_col().update_many({}, {"$set": {"flags_pending_until": None}})

        synced(initial_sync=None)

        assert email_metadata_col().find_one({"user_id": user["id"]})["replied_at"]


class TestServerSideChanges:
    def test_mail_moved_to_trash_on_the_server_is_trashed_locally(self, api, mailbox, inbox, synced, user, imap_server):
        inbox("<a@x>")
        synced()
        uid = imap_server.find("INBOX", "<a@x>")
        raw, flags = imap_server.folders["INBOX"].messages.pop(uid)
        imap_server.deliver(raw, "[Gmail]/Trash", flags)

        synced(initial_sync=None)

        doc = email_metadata_col().find_one({"user_id": user["id"]})
        assert doc["state"] == TRASHED and doc["imap_uid"] is None

    def test_mail_that_simply_left_the_inbox_is_archived(self, api, mailbox, inbox, synced, user, imap_server):
        inbox("<a@x>")
        synced()
        imap_server.folders["INBOX"].messages.clear()

        synced(initial_sync=None)

        assert email_metadata_col().find_one({"user_id": user["id"]})["state"] == ARCHIVED

    def test_mail_restored_on_the_server_returns_to_the_inbox(self, api, mailbox, inbox, synced,
                                                              user, imap_server):
        inbox("<a@x>")
        synced()
        email_id = emails_of(user["id"])[0]["_id"]
        api.post(f"/emails/{email_id}/archive/")  # also moves it out of INBOX on the server
        assert imap_server.find("INBOX", "<a@x>") is None

        # The user drags it back to the inbox in their other mail client.
        uid = imap_server.find("[Gmail]/All Mail", "<a@x>")
        raw, flags = imap_server.folders["[Gmail]/All Mail"].messages.pop(uid)
        imap_server.deliver(raw, "INBOX", flags)

        result = synced(initial_sync=None)

        assert result["synced"] == 0, "the message must not be imported a second time"
        assert email_metadata_col().find_one({"_id": email_id})["state"] == INBOX

    def test_permanently_deleted_mail_is_not_imported_again(self, api, mailbox, inbox, synced, user):
        inbox("<a@x>")
        synced()
        email_id = emails_of(user["id"])[0]["_id"]
        api.post(f"/emails/{email_id}/delete/")

        assert synced(initial_sync="all")["synced"] == 0
        assert emails_of(user["id"]) == []
        assert deleted_messages_col().count_documents({"message_id": "<a@x>"}) == 1


class TestRobustness:
    def test_wrong_password_reports_a_helpful_error(self, api, mailbox, inbox, imap_server):
        inbox("<a@x>")
        imap_server.password = "changed-elsewhere"

        status, body = api.post(f"/mailboxes/{mailbox['id']}/sync/", {})

        assert status == 502
        assert "App Password" in body["error"]
        assert mailboxes_col().find_one({})["sync_status"] == "error"
        assert mailboxes_col().find_one({})["last_sync_error"]

    def test_a_concurrent_sync_is_skipped_rather_than_duplicated(self, api, mailbox, inbox):
        inbox("<a@x>")
        mailboxes_col().update_many({}, {"$set": {"sync_status": "syncing",
                                                  "sync_started_at": datetime.now(timezone.utc)}})

        status, body = api.post(f"/mailboxes/{mailbox['id']}/sync/", {})

        assert status == 200 and body["skipped_reason"] == "already_syncing"

    def test_a_stale_lock_does_not_block_syncing_forever(self, api, mailbox, inbox):
        inbox("<a@x>")
        mailboxes_col().update_many({}, {"$set": {
            "sync_status": "syncing",
            "sync_started_at": datetime.now(timezone.utc) - timedelta(hours=1),
        }})

        assert api.post(f"/mailboxes/{mailbox['id']}/sync/", {})[1]["synced"] == 1

    def test_one_unparsable_message_does_not_stop_the_others(self, api, mailbox, inbox, imap_server, synced, user):
        inbox("<good1@x>", subject="Fine")
        imap_server.deliver(b"this is not a valid email at all")
        inbox("<good2@x>", subject="Also fine")

        result = synced()

        assert result["synced"] == 3, "a junk message still becomes a (near empty) email, never a crash"
        assert {"Fine", "Also fine"} <= {doc["subject"] for doc in emails_of(user["id"])}

    def test_stopping_a_sync_marks_the_mailbox_cancelled(self, api, mailbox, inbox):
        inbox("<a@x>")
        mailboxes_col().update_many({}, {"$set": {"sync_status": "syncing",
                                                  "sync_started_at": datetime.now(timezone.utc)}})

        status, body = api.post(f"/mailboxes/{mailbox['id']}/stop-sync/")

        assert status == 200 and body["stopped"] is True
        assert mailboxes_col().find_one({})["sync_status"] == "cancelled"


class TestFetchBatching:
    """Fetches are batched by count and by bytes so memory stays bounded."""

    def _batches_for(self, sizes: list[int], mailbox, imap_server):
        run = sync._MailboxSync(object(), mailbox, "u", "m")
        run._message_sizes = lambda uids: dict(enumerate(sizes, start=1))
        return run._batches(list(range(1, len(sizes) + 1)))

    def test_small_messages_are_grouped_up_to_the_count_limit(self, mailbox, imap_server):
        batches = self._batches_for([1024] * (FETCH_BATCH * 2 + 5), mailbox, imap_server)
        assert [len(b) for b in batches] == [FETCH_BATCH, FETCH_BATCH, 5]

    def test_large_messages_are_split_to_respect_the_byte_limit(self, mailbox, imap_server):
        half = FETCH_BATCH_BYTES // 2 + 1
        batches = self._batches_for([half] * 4, mailbox, imap_server)
        assert [len(b) for b in batches] == [1, 1, 1, 1]

    def test_a_single_huge_message_is_still_fetched(self, mailbox, imap_server):
        batches = self._batches_for([FETCH_BATCH_BYTES * 3], mailbox, imap_server)
        assert batches == [[1]]

    def test_every_uid_is_fetched_exactly_once(self, mailbox, imap_server):
        batches = self._batches_for([1024] * 250, mailbox, imap_server)
        flattened = [uid for batch in batches for uid in batch]
        assert flattened == sorted(flattened) == list(range(1, 251))


def test_sync_enriches_every_imported_email(api, mailbox, inbox, synced, user, openai):
    """Labels, priority and embeddings are applied even though they run on a worker thread."""
    from .prompt_match import PRIORITY_BATCH

    openai.script = {
        PRIORITY_BATCH: lambda system, user_message: "[" + ", ".join(
            ['{"priority": "high"}'] * len(user_message.split("[")[1:])) + "]",
    }
    for i in range(3):
        inbox(f"<m{i}@x>", subject=f"Urgent {i}", minutes_ago=i + 1)

    synced()

    docs = emails_of(user["id"])
    assert len(docs) == 3
    assert all(doc["priority"] == "high" for doc in docs)
    assert all(doc.get("vector_indexed") for doc in docs)
