"""Sending, replying and forwarding over SMTP."""

import pytest

from database.db import email_metadata_col


def body_text(msg):
    part = msg.get_body(("plain",))
    return part.get_content() if part else ""


@pytest.fixture
def received_email(api, mailbox, inbox, synced):
    inbox("<orig@x>", sender="Alice <alice@example.com>", subject="Quarterly report",
          body="Please review the numbers.", minutes_ago=15,
          attachments=[("report.txt", b"the numbers", "text/plain")])
    synced()
    return str(email_metadata_col().find_one({})["_id"])


class TestSend:
    def test_sending_delivers_and_records_the_message(self, api, mailbox, smtp):
        status, body = api.post("/emails/send/", {
            "mailbox_id": mailbox["id"], "to": ["bob@example.com"], "cc": ["carol@example.com"],
            "subject": "Status update", "body": "All on track.",
        })

        assert status == 201 and body["status"] == "sent"
        msg = smtp.sent[-1]
        assert msg["To"] == "bob@example.com" and msg["Cc"] == "carol@example.com"
        assert msg["Subject"] == "Status update"
        assert msg["Message-ID"].endswith("@example.com>"), "Message-ID must use the sender's domain"
        assert "All on track." in body_text(msg)

    def test_a_sent_email_appears_in_the_sent_folder(self, api, mailbox, smtp):
        api.post("/emails/send/", {"mailbox_id": mailbox["id"], "to": ["bob@example.com"],
                                   "subject": "Hi", "body": "Hello"})

        status, body = api.get("/emails/list/", folder="sent")
        assert status == 200 and body["total"] == 1
        assert body["emails"][0]["state"] == "sent" and body["emails"][0]["read"] is True
        assert api.get("/emails/list/")[1]["total"] == 0, "sent mail must not show up in the inbox"

    def test_a_copy_is_filed_on_the_imap_server(self, api, mailbox, smtp, imap_server):
        api.post("/emails/send/", {"mailbox_id": mailbox["id"], "to": ["bob@example.com"],
                                   "subject": "Hi", "body": "Hello"})
        assert imap_server.find("[Gmail]/Sent Mail", smtp.sent[-1]["Message-ID"]) is not None

    @pytest.mark.parametrize("payload", [
        {"to": ["not-an-email"], "subject": "s", "body": "b"},
        {"to": [], "subject": "s", "body": "b"},
        {"subject": "s", "body": "b"},
        {"to": ["a@b.co"], "subject": "s"},
    ])
    def test_invalid_requests_are_rejected(self, api, mailbox, smtp, payload):
        status, _ = api.post("/emails/send/", {"mailbox_id": mailbox["id"], **payload})
        assert status == 400
        assert smtp.sent == []

    def test_sending_from_an_unknown_mailbox_is_rejected(self, api, user, smtp):
        status, body = api.post("/emails/send/", {
            "mailbox_id": "6a44b978facff92e6fc5c20b", "to": ["a@b.co"], "subject": "s", "body": "b"})
        assert status == 400 and body["error"] == "Mailbox not found"

    def test_a_refused_recipient_is_reported_as_an_error(self, api, mailbox, smtp):
        smtp.refuse = {"bob@example.com": (550, b"No such user")}

        status, body = api.post("/emails/send/", {"mailbox_id": mailbox["id"], "to": ["bob@example.com"],
                                                  "subject": "Hi", "body": "Hello"})

        assert status == 400 and "refused" in body["error"]
        assert email_metadata_col().count_documents({"state": "sent"}) == 0, "nothing should be filed as sent"

    def test_a_bad_smtp_password_is_reported_clearly(self, api, mailbox, smtp):
        smtp.password = "rotated"

        status, body = api.post("/emails/send/", {"mailbox_id": mailbox["id"], "to": ["bob@example.com"],
                                                  "subject": "Hi", "body": "Hello"})

        assert status == 400 and "App Password" in body["error"]


class TestReply:
    def test_replying_goes_to_the_sender_and_threads_correctly(self, api, mailbox, received_email, smtp):
        status, body = api.post(f"/emails/reply/{received_email}/", {"body": "Looks good to me."})

        assert status == 201
        msg = smtp.sent[-1]
        assert msg["To"] == "alice@example.com"
        assert msg["Subject"] == "Re: Quarterly report"
        assert msg["In-Reply-To"] == "<orig@x>" and "<orig@x>" in msg["References"]
        assert "Looks good to me." in body_text(msg)
        assert "> Please review the numbers." in body_text(msg), "the original should be quoted"
        assert body["sent_reply"]["body"] == "Looks good to me."

    def test_the_reply_is_recorded_on_the_conversation(self, api, received_email, smtp):
        api.post(f"/emails/reply/{received_email}/", {"body": "Thanks"})

        status, email = api.get(f"/emails/detail/{received_email}/")
        assert status == 200
        assert len(email["sent_replies"]) == 1
        assert email["replied_at"] and email["read"] is True

    def test_replying_marks_the_message_answered_on_the_server(self, api, received_email, smtp, imap_server):
        api.post(f"/emails/reply/{received_email}/", {"body": "Thanks"})
        assert b"\\Answered" in imap_server.flags_of("INBOX", "<orig@x>")

    def test_subject_already_prefixed_is_not_prefixed_again(self, api, mailbox, inbox, synced, smtp):
        inbox("<r@x>", subject="Re: Already a reply", minutes_ago=5)
        synced()
        email_id = str(email_metadata_col().find_one({})["_id"])

        api.post(f"/emails/reply/{email_id}/", {"body": "Sure"})

        assert smtp.sent[-1]["Subject"] == "Re: Already a reply"

    def test_an_explicit_recipient_overrides_the_sender(self, api, received_email, smtp):
        api.post(f"/emails/reply/{received_email}/", {"to": ["someone@else.com"], "body": "Hi"})
        assert smtp.sent[-1]["To"] == "someone@else.com"

    def test_a_reply_needs_a_body(self, api, received_email, smtp):
        assert api.post(f"/emails/reply/{received_email}/", {"body": ""})[0] == 400
        assert smtp.sent == []

    def test_replying_to_a_missing_email_is_rejected(self, api, mailbox, smtp):
        status, body = api.post("/emails/reply/nope/", {"body": "Hi"})
        assert status == 400 and body["error"] == "Email not found"

    def test_replies_can_be_removed_from_the_conversation(self, api, received_email, smtp):
        api.post(f"/emails/reply/{received_email}/", {"body": "Thanks"})

        status, email = api.delete(f"/emails/delete-sent-reply/{received_email}/0/")
        assert status == 200 and email["sent_replies"] == []
        assert api.delete(f"/emails/delete-sent-reply/{received_email}/5/")[0] == 404


class TestForward:
    def test_forwarding_includes_the_original_and_its_attachments(self, api, received_email, smtp):
        status, body = api.post(f"/emails/forward/{received_email}/", {
            "to": ["boss@example.com"], "body": "FYI"})

        assert status == 201
        msg = smtp.sent[-1]
        assert msg["Subject"] == "Fwd: Quarterly report"
        assert [part.get_filename() for part in msg.iter_attachments()] == ["report.txt"]
        text = body_text(msg)
        assert "FYI" in text and "Forwarded message" in text and "alice@example.com" in text

    def test_a_forward_is_filed_as_sent_with_its_attachments(self, api, received_email, smtp):
        status, body = api.post(f"/emails/forward/{received_email}/", {"to": ["boss@example.com"]})

        forwarded_id = body["id"]
        status, email = api.get(f"/emails/detail/{forwarded_id}/")
        assert email["state"] == "sent" and email["has_attachment"] is True
        assert api.get(f"/emails/attachment/{forwarded_id}/0/")[0] == 200

    def test_forwarding_needs_a_recipient(self, api, received_email, smtp):
        assert api.post(f"/emails/forward/{received_email}/", {"to": []})[0] == 400
        assert smtp.sent == []
