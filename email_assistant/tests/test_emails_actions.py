"""Flags, folder moves, snoozing, bulk actions and permanent deletion."""

import pytest

from api.controllers.mailboxes import imap
from database.db import email_bodies_col, email_metadata_col


@pytest.fixture
def three_emails(api, mailbox, inbox, synced):
    for index in range(3):
        inbox(f"<m{index}@x>", subject=f"Message {index}", minutes_ago=index + 1)
    synced()
    return [str(doc["_id"]) for doc in email_metadata_col().find({}).sort("subject", 1)]


def state_of(email_id):
    return email_metadata_col().find_one({"_id": email_id})["state"]


def counts(api):
    return api.get("/emails/folder-counts/")[1]


class TestFlags:
    def test_marking_read_and_starred_updates_the_server_too(self, api, three_emails, imap_server):
        status, body = api.patch(f"/emails/{three_emails[0]}/update/", {"read": True, "starred": True})

        assert status == 200 and body["read"] and body["starred"]
        assert imap.SEEN in imap_server.flags_of("INBOX", "<m0@x>")
        assert imap.FLAGGED in imap_server.flags_of("INBOX", "<m0@x>")

    def test_unstarring_clears_the_server_flag(self, api, three_emails, imap_server):
        api.patch(f"/emails/{three_emails[0]}/update/", {"starred": True})
        api.patch(f"/emails/{three_emails[0]}/update/", {"starred": False})
        assert imap.FLAGGED not in imap_server.flags_of("INBOX", "<m0@x>")

    def test_labels_can_be_replaced(self, api, three_emails):
        status, body = api.patch(f"/emails/{three_emails[0]}/update/", {"labels": ["Work", "Urgent"]})
        assert status == 200 and body["labels"] == ["Work", "Urgent"]

    def test_an_empty_update_is_rejected(self, api, three_emails):
        assert api.patch(f"/emails/{three_emails[0]}/update/", {})[0] == 400

    def test_updating_a_missing_email_is_a_404(self, api, user):
        assert api.patch("/emails/nope/update/", {"read": True})[0] == 404

    def test_mark_all_read_then_unread(self, api, three_emails):
        assert api.post("/emails/mark-all-read/")[1]["marked"] == 3
        assert api.get("/emails/stats/")[1]["total_unread"] == 0

        assert api.post("/emails/mark-all-unread/")[1]["marked"] == 3
        assert api.get("/emails/stats/")[1]["total_unread"] == 3

    def test_marking_a_conversation_read_marks_its_replies_on_the_server(
            self, api, mailbox, inbox, synced, imap_server):
        inbox("<root@x>", minutes_ago=30)
        inbox("<reply@x>", in_reply_to="<root@x>", minutes_ago=10)
        synced()
        email_id = str(email_metadata_col().find_one({})["_id"])

        api.patch(f"/emails/{email_id}/update/", {"read": True})

        assert imap.SEEN in imap_server.flags_of("INBOX", "<root@x>")
        assert imap.SEEN in imap_server.flags_of("INBOX", "<reply@x>")


class TestFolderMoves:
    @pytest.mark.parametrize("action, expected_state, server_folder", [
        ("archive", "archived", "[Gmail]/All Mail"),
        ("trash", "trashed", "[Gmail]/Trash"),
        ("spam", "spam", "[Gmail]/Spam"),
    ])
    def test_moving_updates_both_sides(self, api, three_emails, imap_server, action, expected_state, server_folder):
        status, _ = api.post(f"/emails/{three_emails[0]}/{action}/")

        assert status == 200
        assert state_of(three_emails[0]) == expected_state
        assert imap_server.find(server_folder, "<m0@x>") is not None
        assert imap_server.find("INBOX", "<m0@x>") is None

    def test_an_email_is_only_ever_in_one_folder(self, api, three_emails):
        api.post(f"/emails/{three_emails[0]}/spam/")
        after = counts(api)
        assert after["spam"] == 1 and after["trash"] == 0 and after["inbox_total"] == 2

    def test_moving_back_to_the_inbox_restores_it(self, api, three_emails, imap_server):
        api.post(f"/emails/{three_emails[0]}/trash/")
        status, _ = api.post(f"/emails/{three_emails[0]}/move-to-inbox/")

        assert status == 200 and state_of(three_emails[0]) == "inbox"
        assert imap_server.find("INBOX", "<m0@x>") is not None

    def test_restoring_sent_mail_returns_it_to_sent(self, api, mailbox, smtp, user):
        api.post("/emails/send/", {"mailbox_id": mailbox["id"], "to": ["someone@example.com"],
                                   "subject": "Hello", "body": "Hi"})
        sent_id = str(email_metadata_col().find_one({"state": "sent"})["_id"])

        api.post(f"/emails/{sent_id}/trash/")
        assert state_of(sent_id) == "trashed"

        api.post(f"/emails/{sent_id}/move-to-inbox/")
        assert state_of(sent_id) == "sent", "sent mail must not reappear in the inbox"

    def test_moving_a_missing_email_is_a_404(self, api, user):
        for action in ("archive", "trash", "spam", "move-to-inbox"):
            assert api.post(f"/emails/nope/{action}/")[0] == 404, action


class TestSnooze:
    def test_snoozing_hides_an_email_until_it_returns(self, api, three_emails):
        status, _ = api.post(f"/emails/{three_emails[0]}/snooze/", {"hours": 3})

        assert status == 200
        assert counts(api)["snoozed"] == 1 and counts(api)["inbox_total"] == 2

        email_metadata_col().update_one({"_id": three_emails[0]}, {"$set": {"snoozed_until": None}})
        assert counts(api)["inbox_total"] == 3

    @pytest.mark.parametrize("hours", [0, -5, "soon"])
    def test_invalid_snooze_durations_are_rejected(self, api, three_emails, hours):
        assert api.post(f"/emails/{three_emails[0]}/snooze/", {"hours": hours})[0] == 400

    def test_moving_an_email_clears_its_snooze(self, api, three_emails):
        api.post(f"/emails/{three_emails[0]}/snooze/", {"hours": 3})
        api.post(f"/emails/{three_emails[0]}/archive/")
        assert email_metadata_col().find_one({"_id": three_emails[0]})["snoozed_until"] is None


class TestBulkActions:
    def test_bulk_actions_report_what_they_could_not_find(self, api, three_emails):
        status, body = api.post("/emails/bulk-trash/", {"email_ids": three_emails[:2] + ["ghost"]})

        assert status == 200
        assert body["processed"] == 2 and body["failed"] == ["ghost"]
        assert counts(api)["trash"] == 2

    def test_bulk_update_sets_flags_for_many_at_once(self, api, three_emails):
        status, body = api.post("/emails/bulk-update/", {"email_ids": three_emails, "read": True, "starred": True})

        assert status == 200 and body["processed"] == 3
        assert email_metadata_col().count_documents({"read": True, "starred": True}) == 3

    def test_bulk_endpoints_validate_their_input(self, api, three_emails):
        assert api.post("/emails/bulk-trash/", {"email_ids": []})[0] == 400
        assert api.post("/emails/bulk-trash/", {})[0] == 400
        assert api.post("/emails/bulk-update/", {"email_ids": three_emails})[0] == 400
        assert api.post("/emails/bulk-snooze/", {"email_ids": three_emails, "hours": 0})[0] == 400

    def test_bulk_move_to_inbox_restores_everything(self, api, three_emails):
        api.post("/emails/bulk-archive/", {"email_ids": three_emails})
        assert counts(api)["archive"] == 3

        api.post("/emails/bulk-move-to-inbox/", {"email_ids": three_emails})
        assert counts(api)["inbox_total"] == 3

    def test_a_user_cannot_act_on_another_users_emails(self, api, three_emails, client):
        from .conftest import ApiClient

        other = ApiClient(client)
        other.login(email="intruder@example.com")

        status, body = other.post("/emails/bulk-trash/", {"email_ids": three_emails})

        assert body["processed"] == 0 and len(body["failed"]) == 3
        assert counts(api)["inbox_total"] == 3


class TestDeletion:
    def test_deleting_removes_the_email_and_everything_attached_to_it(
            self, api, mailbox, inbox, synced, imap_server, user):
        inbox("<gone@x>", html="<p>rich</p>", attachments=[("f.txt", b"data", "text/plain")])
        synced()
        email_id = str(email_metadata_col().find_one({})["_id"])

        status, _ = api.post(f"/emails/{email_id}/delete/")

        assert status == 200
        assert email_metadata_col().count_documents({"_id": email_id}) == 0
        assert email_bodies_col().count_documents({"email_id": email_id}) == 0
        assert imap_server.find("[Gmail]/Trash", "<gone@x>") is not None

    def test_delete_all_clears_the_mailbox_but_keeps_it_connected(self, api, three_emails, mailbox):
        status, body = api.post("/emails/delete-all/")

        assert status == 200 and body["deleted"] == 3
        assert email_metadata_col().count_documents({}) == 0
        assert email_bodies_col().count_documents({}) == 0
        assert api.get("/mailboxes/")[1][0]["id"] == mailbox["id"]

    def test_deleting_a_missing_email_is_a_404(self, api, user):
        assert api.post("/emails/nope/delete/")[0] == 404
