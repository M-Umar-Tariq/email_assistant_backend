
"""Calendar meeting management services."""

import uuid
from datetime import datetime, timedelta, timezone

from api.controllers.calendar import dal


# --------------------------------------------------
# Constants
# --------------------------------------------------

DEFAULT_TITLE = "Meeting"

MAX_TITLE_LENGTH = 500
MAX_LINK_LENGTH = 2000
MAX_NOTES_LENGTH = 4000
MAX_ATTENDEES = 100

DEFAULT_WINDOW = timedelta(days=1)


# --------------------------------------------------
# Parse Date and Time
# --------------------------------------------------

def _parse_dt(value) -> datetime | None:

    # Use datetime directly if already provided
    if isinstance(value, datetime):
        parsed = value

    else:
        try:
            parsed = datetime.fromisoformat(
                str(value).replace("Z", "+00:00")
            )

        except (TypeError, ValueError):
            return None

    # Assume UTC if timezone is missing
    if not parsed.tzinfo:
        parsed = parsed.replace(tzinfo=timezone.utc)

    return parsed


# --------------------------------------------------
# Clean Mailbox ID
# --------------------------------------------------

def _clean_mailbox_id(value) -> str | None:

    if not value:
        return None

    return str(value).strip() or None


# --------------------------------------------------
# Validate Editable Meeting Fields
# --------------------------------------------------

def editable_fields(data: dict) -> dict:
    """Clean meeting fields for creation and updates."""

    fields = {}

    # Meeting title
    if "title" in data:
        title = (data.get("title") or "").strip()
        title = title[:MAX_TITLE_LENGTH]

        fields["title"] = title or DEFAULT_TITLE

    # Meeting location
    if "location" in data:
        fields["location"] = data.get("location") or None

    # Meeting link
    if "meeting_link" in data:
        link = str(
            data.get("meeting_link") or ""
        ).strip()

        link = link[:MAX_LINK_LENGTH]

        fields["meeting_link"] = link or None

    # Meeting attendees
    if isinstance(data.get("attendees"), list):
        attendees = []

        for person in data["attendees"]:
            name = str(person).strip()

            if name:
                attendees.append(name)

        fields["attendees"] = attendees[:MAX_ATTENDEES]

    # Meeting notes
    if "notes" in data:
        notes = data.get("notes") or ""
        fields["notes"] = notes[:MAX_NOTES_LENGTH]

    # Mailbox ID
    if "mailbox_id" in data:
        fields["mailbox_id"] = _clean_mailbox_id(
            data.get("mailbox_id")
        )

    return fields


# --------------------------------------------------
# Serialize Meeting
# --------------------------------------------------

def serialize_meeting(doc: dict) -> dict:
    """Convert a database meeting into an API response."""

    return {
        "id": str(doc["_id"]),
        "title": doc.get("title", ""),
        "start": doc["start"].isoformat(),
        "end": doc["end"].isoformat(),
        "location": doc.get("location"),
        "meeting_link": doc.get("meeting_link"),
        "attendees": doc.get("attendees") or [],
        "notes": doc.get("notes") or "",
        "source": doc.get("source", "manual"),
        "email_id": doc.get("email_id"),
        "mailbox_id": doc.get("mailbox_id"),
        "conflict": bool(doc.get("conflict")),
    }


# --------------------------------------------------
# Detect Meeting Conflicts
# --------------------------------------------------

def recompute_conflicts(user_id: str) -> None:
    """Find overlapping meetings and update their conflict flags."""

    # Get user's meeting time windows
    meetings = dal.find_user_meeting_windows(user_id)

    conflicting = set()

    # Compare each meeting with later meetings
    for index, current in enumerate(meetings):

        for other in meetings[index + 1:]:

            # Stop if the next meeting starts
            # after the current meeting ends
            if other["start"] >= current["end"]:
                break

            # Both meetings have a conflict
            conflicting.add(current["_id"])
            conflicting.add(other["_id"])

    # Update conflict flags in database
    dal.set_conflict_flags(
        user_id,
        list(conflicting),
    )


# --------------------------------------------------
# List User Meetings
# --------------------------------------------------

def list_meetings(
    user_id: str,
    start_date: str | None,
    end_date: str | None,
    mailbox_id: str | None = None,
) -> list[dict]:

    # Filter meetings belonging to user
    query = {
        "user_id": user_id
    }

    # Parse optional date filters
    window_start = (
        _parse_dt(start_date)
        if start_date
        else None
    )

    window_end = (
        _parse_dt(end_date)
        if end_date
        else None
    )

    # If only start is provided, use a one-day window
    if window_start and not window_end:
        window_end = window_start + DEFAULT_WINDOW

    # Find meetings overlapping the requested window
    if window_start and window_end:
        query["start"] = {
            "$lt": window_end
        }

        query["end"] = {
            "$gt": window_start
        }

    # Optional mailbox filter
    if mailbox_id:
        query["mailbox_id"] = mailbox_id

    # Retrieve meetings
    meetings = dal.find_meetings(query)

    # Format results
    results = []

    for meeting in meetings:
        results.append(
            serialize_meeting(meeting)
        )

    return results


# --------------------------------------------------
# Create Meeting
# --------------------------------------------------

def create_meeting(
    user_id: str,
    data: dict,
) -> tuple[dict | None, list[str]]:

    # Parse meeting times
    start = _parse_dt(data.get("start"))
    end = _parse_dt(data.get("end"))

    # Validate meeting times
    if not start or not end or end <= start:
        return None, []

    # Find existing overlapping meetings
    overlaps = dal.find_overlapping_titles(
        user_id,
        start,
        end,
    )

    # Prepare meeting document
    meeting = {
        "_id": str(uuid.uuid4()),
        "user_id": user_id,
        "title": DEFAULT_TITLE,
        "start": start,
        "end": end,
        "location": None,
        "meeting_link": None,
        "attendees": [],
        "notes": "",
        "source": "manual",
        "email_id": None,
        "mailbox_id": None,
        "conflict": False,
        "created_at": datetime.now(timezone.utc),

        # Apply editable fields
        **editable_fields(data),
    }

    # Save meeting
    dal.insert_meeting(meeting)

    # Recalculate meeting conflicts
    recompute_conflicts(user_id)

    # Retrieve saved meeting
    saved_meeting = dal.find_meeting_by_id(
        meeting["_id"]
    )

    return serialize_meeting(saved_meeting), overlaps


# --------------------------------------------------
# Update Meeting
# --------------------------------------------------

def update_meeting(
    user_id: str,
    meeting_id: str,
    data: dict,
) -> tuple[dict | None, str | None]:
    """Return updated meeting or an error message."""

    # Find existing meeting
    existing = dal.find_meeting_by_id(
        meeting_id,
        user_id=user_id,
    )

    if not existing:
        return None, "Meeting not found"

    # Get editable fields
    updates = editable_fields(data)

    # Check whether start or end time is being changed
    if "start" in data or "end" in data:

        # Use new start if provided
        if "start" in data:
            start = _parse_dt(data["start"])
        else:
            start = existing["start"]

        # Use new end if provided
        if "end" in data:
            end = _parse_dt(data["end"])
        else:
            end = existing["end"]

        # Validate updated times
        if not start or not end or end <= start:
            return None, "Invalid start/end times"

        updates["start"] = start
        updates["end"] = end

    # Save updates if any fields changed
    if updates:
        dal.update_meeting(
            meeting_id,
            updates,
        )

        # Recalculate conflict flags
        recompute_conflicts(user_id)

    # Retrieve updated meeting
    updated_meeting = dal.find_meeting_by_id(
        meeting_id
    )

    return serialize_meeting(updated_meeting), None


# --------------------------------------------------
# Delete Meeting
# --------------------------------------------------

def delete_meeting(
    user_id: str,
    meeting_id: str,
) -> bool:

    # Delete meeting
    deleted = dal.delete_meeting(
        user_id,
        meeting_id,
    )

    if not deleted:
        return False

    # Recalculate remaining conflicts
    recompute_conflicts(user_id)

    return True


# --------------------------------------------------
# Create or Update Meeting from Email
# --------------------------------------------------

def upsert_meeting_from_email(
    user_id: str,
    email_id: str,
    mailbox_id: str,
    details: dict,
) -> dict | None:
    """Create or update a meeting detected in an email."""

    # Parse meeting times
    start = _parse_dt(details.get("start"))
    end = _parse_dt(details.get("end"))

    # Validate meeting times
    if not start or not end or end <= start:
        return None

    # Prepare meeting fields
    fields = {
        "title": (
            details.get("title") or DEFAULT_TITLE
        )[:MAX_TITLE_LENGTH],
        "start": start,
        "end": end,
        "location": details.get("location"),
        "attendees": details.get("attendees") or [],
        "source": "email",
        "mailbox_id": mailbox_id,
    }

    # Check if email already has a meeting
    existing = dal.find_meeting_by_email(
        user_id,
        email_id,
    )

    if existing:
        # Update existing meeting
        meeting_id = existing["_id"]

        dal.update_meeting(
            meeting_id,
            fields,
        )

    else:
        # Create new meeting
        meeting_id = str(uuid.uuid4())

        meeting = {
            **fields,
            "_id": meeting_id,
            "user_id": user_id,
            "email_id": email_id,
            "notes": "",
            "meeting_link": None,
            "conflict": False,
            "created_at": datetime.now(timezone.utc),
        }

        dal.insert_meeting(meeting)

    # Recalculate conflicts
    recompute_conflicts(user_id)

    # Retrieve meeting
    saved_meeting = dal.find_meeting_by_id(
        meeting_id
    )

    return serialize_meeting(saved_meeting)


# --------------------------------------------------
# Today's Meeting Statistics
# --------------------------------------------------

def today_meeting_stats(
    user_id: str,
    mailbox_id: str | None = None,
) -> dict:
    """Get today's meetings that have not ended yet."""

    # Current UTC time
    now = datetime.now(timezone.utc)

    # Start of today (UTC)
    start_of_day = now.replace(
        hour=0,
        minute=0,
        second=0,
        microsecond=0,
    )

    # End of today (UTC)
    end_of_day = start_of_day + timedelta(days=1)

    # Find meetings that have not ended
    query = {
        "user_id": user_id,
        "start": {
            "$lt": end_of_day
        },
        "end": {
            "$gt": now
        },
    }

    # Optional mailbox filter
    if mailbox_id:
        query["mailbox_id"] = mailbox_id

    # Retrieve remaining meetings
    remaining = dal.find_meetings(query)

    # Count meetings with conflicts
    conflict_count = sum(
        1
        for meeting in remaining
        if meeting.get("conflict")
    )

    # Get next meeting
    next_meeting = (
        serialize_meeting(remaining[0])
        if remaining
        else None
    )

    return {
        "meetings_today_count": len(remaining),
        "meetings_today_conflicts": conflict_count,
        "next_meeting": next_meeting,
    }



"""Services for managing AI-detected meeting suggestions."""

from api.controllers.calendar import dal


# --------------------------------------------------
# Constants
# --------------------------------------------------

STATUSES = (
    "pending",
    "added",
    "dismissed",
)


# --------------------------------------------------
# List Emails with Detected Meetings
# --------------------------------------------------

def list_emails_with_meetings(
    user_id: str,
    mailbox_id: str | None = None,
    status: str | None = None,
) -> dict:

    # Get emails and meeting status counts
    emails, counts = dal.find_emails_with_meetings(
        user_id,
        mailbox_id,
        status,
        STATUSES,
    )

    # Calculate total meeting suggestions
    total = sum(counts.values())

    # Return emails and status counts
    return {
        "emails": emails,
        "total": total,
        **counts,
    }


# --------------------------------------------------
# Add Detected Meeting to Calendar
# --------------------------------------------------

def add_to_calendar(
    user_id: str,
    email_id: str,
) -> dict | None:
    """Convert a detected meeting into a calendar event."""

    # Import here to preserve the original import behavior
    from api.controllers.mail.services import get_email

    # Step 1: Find the selected email
    doc = dal.find_email_doc(
        user_id,
        email_id,
    )

    # Step 2: Check whether a meeting was detected
    if not doc:
        return None

    if not isinstance(doc.get("detected_meeting"), dict):
        return None

    # Step 3: Get detected meeting details
    detected = doc["detected_meeting"]

    # Step 4: Prepare meeting information
    meeting_data = {
        **detected,
        "title": (
            detected.get("title")
            or doc.get("subject")
            or "Meeting"
        ),
    }

    # Step 5: Create or update the calendar event
    meeting = upsert_meeting_from_email(
        user_id,
        email_id,
        doc["mailbox_id"],
        meeting_data,
    )

    # Step 6: Check whether the operation succeeded
    if not meeting:
        return None

    # Step 7: Mark the meeting suggestion as added
    dal.mark_meeting_added(
        email_id,
        meeting["id"],
    )

    # Step 8: Get updated email details
    email = get_email(
        user_id,
        email_id,
    )

    # Step 9: Return meeting and email information
    return {
        "meeting": meeting,
        "email": email,
    }


# --------------------------------------------------
# Dismiss Detected Meeting
# --------------------------------------------------

def dismiss(
    user_id: str,
    email_id: str,
) -> dict | None:

    # Import here to preserve the original import behavior
    from api.controllers.mail.services import get_email

    # Step 1: Dismiss the detected meeting suggestion
    matched = dal.dismiss_detected_meeting(
        user_id,
        email_id,
    )

    # Step 2: Return None if no email was matched
    if not matched:
        return None

    # Step 3: Get updated email details
    return get_email(
        user_id,
        email_id,
    )
