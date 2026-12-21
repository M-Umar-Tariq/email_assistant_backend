"""Calendar meetings: manual events, conflicts, and meetings detected in email."""

from datetime import timedelta

import pytest

from database.db import email_metadata_col, meetings_col


def ics(start, end, summary="Design review"):
    return (
        "BEGIN:VCALENDAR\nBEGIN:VEVENT\n"
        f"SUMMARY:{summary}\n"
        f"DTSTART:{start.strftime('%Y%m%dT%H%M%SZ')}\n"
        f"DTEND:{end.strftime('%Y%m%dT%H%M%SZ')}\n"
        "LOCATION:Room 1\nATTENDEE:mailto:bob@example.com\n"
        "END:VEVENT\nEND:VCALENDAR"
    )


def create(api, start, end, **extra):
    return api.post("/calendar/meetings/", {"title": "Meeting", "start": start.isoformat(),
                                   "end": end.isoformat(), **extra})


class TestManualMeetings:
    def test_a_meeting_can_be_created_and_listed(self, api, user, now):
        start, end = now + timedelta(days=1), now + timedelta(days=1, hours=1)

        status, body = create(api, start, end, title="Standup", location="Room 2",
                              attendees=["bob@example.com"], notes="bring numbers")

        assert status == 201 and body["has_overlap"] is False
        meeting = body["meeting"]
        assert meeting["title"] == "Standup" and meeting["source"] == "manual"
        assert meeting["attendees"] == ["bob@example.com"]

        status, listing = api.get("/calendar/meetings/")
        assert status == 200 and len(listing["meetings"]) == 1

    @pytest.mark.parametrize("delta", [timedelta(0), timedelta(hours=-1)])
    def test_an_end_at_or_before_the_start_is_rejected(self, api, user, now, delta):
        assert create(api, now, now + delta)[0] == 400

    def test_unparsable_times_are_rejected(self, api, user):
        assert api.post("/calendar/meetings/", {"title": "x", "start": "soon", "end": "later"})[0] == 400

    def test_a_meeting_can_be_edited(self, api, user, now):
        meeting = create(api, now + timedelta(days=1), now + timedelta(days=1, hours=1))[1]["meeting"]

        status, body = api.patch(f"/calendar/meeting/{meeting['id']}/", {"title": "Renamed", "location": "Room 9"})

        assert status == 200
        assert body["meeting"]["title"] == "Renamed" and body["meeting"]["location"] == "Room 9"

    def test_editing_to_an_invalid_time_is_rejected(self, api, user, now):
        meeting = create(api, now + timedelta(days=1), now + timedelta(days=1, hours=1))[1]["meeting"]
        status, _ = api.patch(f"/calendar/meeting/{meeting['id']}/", {"end": (now - timedelta(days=5)).isoformat()})
        assert status == 400

    def test_a_meeting_can_be_deleted(self, api, user, now):
        meeting = create(api, now + timedelta(days=1), now + timedelta(days=1, hours=1))[1]["meeting"]

        assert api.delete(f"/calendar/meeting/{meeting['id']}/")[0] == 204
        assert api.get("/calendar/meetings/")[1]["meetings"] == []

    def test_unknown_meetings_are_404(self, api, user):
        assert api.patch("/calendar/meeting/nope/", {"title": "x"})[0] == 404
        assert api.delete("/calendar/meeting/nope/")[0] == 404

    def test_another_users_meeting_is_untouchable(self, api, user, now, client):
        from .conftest import ApiClient

        meeting = create(api, now + timedelta(days=1), now + timedelta(days=1, hours=1))[1]["meeting"]
        other = ApiClient(client)
        other.login(email="other@example.com")

        assert other.patch(f"/calendar/meeting/{meeting['id']}/", {"title": "hijacked"})[0] == 404
        assert other.delete(f"/calendar/meeting/{meeting['id']}/")[0] == 404
        assert other.get("/calendar/meetings/")[1]["meetings"] == []


class TestConflicts:
    def test_overlapping_meetings_are_flagged_on_both_sides(self, api, user, now):
        start = now + timedelta(days=1)
        create(api, start, start + timedelta(hours=2), title="First")

        status, body = create(api, start + timedelta(hours=1), start + timedelta(hours=3), title="Second")

        assert status == 201 and body["has_overlap"] is True
        assert body["overlapping_titles"] == ["First"]
        assert {meeting["conflict"] for meeting in api.get("/calendar/meetings/")[1]["meetings"]} == {True}

    def test_touching_meetings_do_not_conflict(self, api, user, now):
        start = now + timedelta(days=1)
        create(api, start, start + timedelta(hours=1))

        status, body = create(api, start + timedelta(hours=1), start + timedelta(hours=2))

        assert body["has_overlap"] is False
        assert {meeting["conflict"] for meeting in api.get("/calendar/meetings/")[1]["meetings"]} == {False}

    def test_moving_a_meeting_away_clears_the_conflict(self, api, user, now):
        start = now + timedelta(days=1)
        create(api, start, start + timedelta(hours=2), title="First")
        second = create(api, start + timedelta(hours=1), start + timedelta(hours=3))[1]["meeting"]

        api.patch(f"/calendar/meeting/{second['id']}/", {
            "start": (start + timedelta(days=5)).isoformat(),
            "end": (start + timedelta(days=5, hours=1)).isoformat(),
        })

        assert {meeting["conflict"] for meeting in api.get("/calendar/meetings/")[1]["meetings"]} == {False}

    def test_deleting_one_of_two_clears_the_other(self, api, user, now):
        start = now + timedelta(days=1)
        first = create(api, start, start + timedelta(hours=2))[1]["meeting"]
        create(api, start + timedelta(hours=1), start + timedelta(hours=3))

        api.delete(f"/calendar/meeting/{first['id']}/")

        assert api.get("/calendar/meetings/")[1]["meetings"][0]["conflict"] is False


class TestDateRange:
    def test_listing_can_be_limited_to_a_window(self, api, user, now):
        create(api, now + timedelta(days=1), now + timedelta(days=1, hours=1), title="Soon")
        create(api, now + timedelta(days=20), now + timedelta(days=20, hours=1), title="Later")

        status, body = api.get("/calendar/meetings/", start_date=now.isoformat(),
                               end_date=(now + timedelta(days=7)).isoformat())

        assert status == 200
        assert [meeting["title"] for meeting in body["meetings"]] == ["Soon"]

    def test_a_meeting_overlapping_the_window_edge_is_included(self, api, user, now):
        create(api, now + timedelta(days=6, hours=20), now + timedelta(days=7, hours=4), title="Spanning")

        body = api.get("/calendar/meetings/", start_date=now.isoformat(),
                       end_date=(now + timedelta(days=7)).isoformat())[1]

        assert [meeting["title"] for meeting in body["meetings"]] == ["Spanning"]


class TestMeetingsFromEmail:
    @pytest.fixture
    def invitation(self, api, mailbox, inbox, synced, now):
        start = now + timedelta(days=1)
        inbox("<invite@x>", sender="Carol <carol@example.com>", subject="Invitation: Design review",
              body="Please join us.", minutes_ago=5, ics=ics(start, start + timedelta(hours=1)))
        synced()
        return str(email_metadata_col().find_one({})["_id"])

    def test_a_calendar_attachment_is_detected_but_not_added_automatically(self, api, invitation):
        status, body = api.get("/calendar/emails/")

        assert status == 200 and body["pending"] == 1
        detected = body["emails"][0]["detected_meeting"]
        assert detected["title"] == "Design review" and detected["location"] == "Room 1"
        assert api.get("/calendar/meetings/")[1]["meetings"] == [], "detection must not create the event"

    def test_approving_adds_it_to_the_calendar(self, api, invitation):
        status, body = api.post(f"/calendar/add/{invitation}/")

        assert status == 201
        assert body["meeting"]["source"] == "email"
        assert body["email"]["meeting_status"] == "added"
        assert len(api.get("/calendar/meetings/")[1]["meetings"]) == 1

    def test_approving_twice_does_not_duplicate_the_event(self, api, invitation):
        api.post(f"/calendar/add/{invitation}/")
        api.post(f"/calendar/add/{invitation}/")

        assert meetings_col().count_documents({}) == 1

    def test_dismissing_hides_the_prompt(self, api, invitation):
        status, body = api.post(f"/calendar/dismiss/{invitation}/")

        assert status == 200 and body["meeting_status"] == "dismissed"
        assert api.get("/calendar/emails/", status="pending")[1]["emails"] == []

    def test_adding_from_an_email_without_a_detection_is_a_404(self, api, mailbox, inbox, synced):
        inbox("<plain@x>", body="No meeting here", minutes_ago=5)
        synced()
        email_id = str(email_metadata_col().find_one({})["_id"])

        assert api.post(f"/calendar/add/{email_id}/")[0] == 404

    def test_deleting_the_email_removes_the_meeting_it_created(self, api, invitation):
        api.post(f"/calendar/add/{invitation}/")

        api.post(f"/emails/delete/{invitation}/")

        assert meetings_col().count_documents({}) == 0

    def test_a_meeting_already_in_the_past_is_not_offered(self, api, mailbox, inbox, synced, now):
        start = now - timedelta(days=3)
        inbox("<old@x>", subject="Invitation: Old meeting", minutes_ago=5,
              ics=ics(start, start + timedelta(hours=1), summary="Old meeting"))
        synced()

        assert api.get("/calendar/emails/")[1]["pending"] == 0
