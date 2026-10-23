"""Parsing raw messages: headers, charsets, bodies, inline images and attachments."""

from datetime import datetime, timezone

from api.mail.parser import normalize_message_id, parse_addresses, parse_message
from api.utils.email_body import clean_email_body

from .fakes import make_message

SENT_AT = datetime(2026, 3, 4, 9, 30, tzinfo=timezone.utc)
PNG = b"\x89PNG\r\n\x1a\n" + b"fake image data"


def parse(**kwargs):
    defaults = {
        "message_id": "<m1@example.com>",
        "sender": "Alice Smith <alice@example.com>",
        "subject": "Quarterly report",
        "body": "Here is the report.",
        "date": SENT_AT,
    }
    return parse_message(make_message(**{**defaults, **kwargs}), fallback_id="<fallback@x>")


def test_reads_headers_body_and_date():
    parsed = parse()
    assert parsed["message_id"] == "<m1@example.com>"
    assert parsed["subject"] == "Quarterly report"
    assert parsed["from_name"] == "Alice Smith"
    assert parsed["from_email"] == "alice@example.com"
    assert parsed["to"] == [{"name": "", "email": "me@example.com"}]
    assert parsed["date"] == SENT_AT
    assert "Here is the report." in parsed["body_text"]


def test_preview_is_plain_text_and_never_empty():
    assert parse(body="  ")["preview"] == "(no preview)"
    assert parse(body="Short note")["preview"] == "Short note"


def test_decodes_encoded_subject_and_sender():
    # RFC 2047 encoded words, as sent by many non-English clients.
    parsed = parse_message(
        make_message("<m@x>", "=?utf-8?B?TcO8bGxlcg==?= <mueller@example.de>",
                     "=?utf-8?Q?Rechnung_f=C3=BCr_M=C3=A4rz?=", "Hallo", SENT_AT),
        fallback_id="<f@x>",
    )
    assert parsed["subject"] == "Rechnung für März"
    assert parsed["from_name"] == "Müller"


def test_decodes_non_utf8_charset():
    parsed = parse(body="Grüße aus München", charset="iso-8859-1")
    assert "Grüße aus München" in parsed["body_text"]


def test_recipient_names_containing_commas_stay_together():
    parsed = parse(to='"Doe, John" <john@example.com>, jane@example.com')
    assert parsed["to"] == [
        {"name": "Doe, John", "email": "john@example.com"},
        {"name": "", "email": "jane@example.com"},
    ]


def test_addresses_are_lowercased_and_invalid_ones_dropped():
    assert parse_addresses("Mixed <Case@Example.COM>, not-an-address") == [
        {"name": "Mixed", "email": "case@example.com"},
    ]


def test_falls_back_to_the_given_id_when_message_id_is_missing():
    raw = make_message("<x@x>", "a@example.com", "s", "b", SENT_AT).replace(b"Message-ID: <x@x>\n", b"")
    assert parse_message(raw, fallback_id="<uid-7@mb>")["message_id"] == "<uid-7@mb>"


def test_message_ids_are_normalised_to_angle_brackets():
    assert normalize_message_id("abc@x") == "<abc@x>"
    assert normalize_message_id("<abc@x>") == "<abc@x>"
    assert normalize_message_id("  ") == ""


def test_html_only_message_yields_readable_text():
    parsed = parse(body="", html="<html><style>p{color:red}</style><body><p>Hello <b>world</b></p></body></html>")
    assert "Hello world" in parsed["body_text"]
    assert "color:red" not in parsed["body_text"]
    assert "<p>" in parsed["body_html"]


def test_threading_headers_are_collected():
    parsed = parse(in_reply_to="<parent@x>", references="<root@x> <parent@x>")
    assert parsed["in_reply_to"] == "<parent@x>"
    assert parsed["references"] == ["<root@x>", "<parent@x>"]


def test_real_attachments_are_kept_with_extracted_text():
    parsed = parse(attachments=[("notes.txt", b"Budget is 100k", "text/plain")])
    assert [a["filename"] for a in parsed["attachments"]] == ["notes.txt"]
    assert parsed["attachments"][0]["text"] == "Budget is 100k"
    assert parsed["attachments"][0]["size"] == len(b"Budget is 100k")


def test_inline_images_referenced_by_the_html_are_body_not_attachments():
    """Senders often mark decorative icons as attachments; they belong to the body."""
    parsed = parse(
        html='<p>Hello</p><img src="cid:logo.png">',
        inline_images=[("logo.png", PNG, "image/png", "logo.png")],
    )
    assert parsed["attachments"] == []
    assert "data:image/png;base64," in parsed["body_html"]
    assert "cid:logo.png" not in parsed["body_html"]


def test_unreferenced_image_is_a_real_attachment():
    parsed = parse(html="<p>See the photo</p>", attachments=[("photo.png", PNG, "image/png")])
    assert [a["filename"] for a in parsed["attachments"]] == ["photo.png"]


def test_calendar_invitation_text_is_extracted():
    ics = "BEGIN:VCALENDAR\nBEGIN:VEVENT\nSUMMARY:Review\nEND:VEVENT\nEND:VCALENDAR"
    parsed = parse(ics=ics)
    assert "BEGIN:VEVENT" in parsed["calendar_text"]


def test_clean_email_body_collapses_tracking_links_and_whitespace():
    raw = "Hi\n\n\n\nsee https://t.example.com/" + "x" * 80 + "   now"
    cleaned = clean_email_body(raw)
    assert "[link]" in cleaned
    assert "\n\n\n" not in cleaned
