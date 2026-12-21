"""OpenAI Native Tool Definitions for the Smart Mail AI Full Assistant."""

# --------------------------------------------------
# Common Parameter Schemas
# --------------------------------------------------

_TARGETING_PROPERTIES = {
    "email_id": {
        "type": "string",
        "description": "The unique database ID of a single target email.",
    },
    "email_ids": {
        "type": "array",
        "items": {"type": "string"},
        "description": "List of specific email IDs to target.",
    },
    "from_email": {
        "type": "string",
        "description": "Filter by sender email address or sender name.",
    },
    "subject": {
        "type": "string",
        "description": "Filter by email subject text.",
    },
    "keywords": {
        "type": "string",
        "description": "Filter by keywords appearing in the subject, sender, or body.",
    },
    "folder": {
        "type": "string",
        "enum": ["inbox", "sent", "trash", "archive", "spam", "star", "snoozed"],
        "description": "Folder to target (default: inbox).",
    },
    "label": {
        "type": "string",
        "description": "Filter by email label name.",
    },
    "read": {
        "type": "boolean",
        "description": "Filter by read status (true for read, false for unread).",
    },
    "starred": {
        "type": "boolean",
        "description": "Filter by starred status (true for starred, false for unstarred).",
    },
    "date_from": {
        "type": "string",
        "description": "Filter emails received on or after this ISO-8601 datetime.",
    },
    "date_to": {
        "type": "string",
        "description": "Filter emails received on or before this ISO-8601 datetime.",
    },
    "mailbox_id": {
        "type": "string",
        "description": "Optional specific mailbox ID to scope the action to.",
    },
    "limit": {
        "type": "integer",
        "description": "Maximum number of emails to apply the action to (default 10, max 50).",
    },
}

_EMPTY_OBJECT_SCHEMA = {
    "type": "object",
    "properties": {
        "mailbox_id": {
            "type": "string",
            "description": "Optional mailbox ID to scope the bulk action to.",
        },
    },
}


# --------------------------------------------------
# Assistant Tools Definition
# --------------------------------------------------

ASSISTANT_TOOLS = [
    # 1. Read / Star / Priority / Labels
    {
        "type": "function",
        "function": {
            "name": "mark_read",
            "description": "Mark one or more emails as read.",
            "parameters": {
                "type": "object",
                "properties": _TARGETING_PROPERTIES,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "mark_unread",
            "description": "Mark one or more emails as unread.",
            "parameters": {
                "type": "object",
                "properties": _TARGETING_PROPERTIES,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "star_email",
            "description": "Star (favorite) one or more emails.",
            "parameters": {
                "type": "object",
                "properties": _TARGETING_PROPERTIES,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "unstar_email",
            "description": "Remove the star from one or more emails.",
            "parameters": {
                "type": "object",
                "properties": _TARGETING_PROPERTIES,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "set_priority",
            "description": "Set the priority level (high, medium, or low) on one or more emails.",
            "parameters": {
                "type": "object",
                "properties": {
                    **_TARGETING_PROPERTIES,
                    "priority": {
                        "type": "string",
                        "enum": ["high", "medium", "low"],
                        "description": "The priority level to assign.",
                    },
                },
                "required": ["priority"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "add_label",
            "description": "Add one or more labels/tags to matching emails.",
            "parameters": {
                "type": "object",
                "properties": {
                    **_TARGETING_PROPERTIES,
                    "labels": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "List of label names to add to the emails.",
                    },
                },
                "required": ["labels"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "remove_label",
            "description": "Remove one or more labels/tags from matching emails.",
            "parameters": {
                "type": "object",
                "properties": {
                    **_TARGETING_PROPERTIES,
                    "labels": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "List of label names to remove from the emails.",
                    },
                },
                "required": ["labels"],
            },
        },
    },

    # 2. Folder Moves / Spam / Restore / Deletion / Snooze
    {
        "type": "function",
        "function": {
            "name": "archive_email",
            "description": "Archive one or more emails out of the inbox.",
            "parameters": {
                "type": "object",
                "properties": _TARGETING_PROPERTIES,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "trash_email",
            "description": "Move one or more emails to the Trash folder.",
            "parameters": {
                "type": "object",
                "properties": _TARGETING_PROPERTIES,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "delete_email",
            "description": "Delete one or more emails (moves to Trash, or permanently deletes if permanent=true).",
            "parameters": {
                "type": "object",
                "properties": {
                    **_TARGETING_PROPERTIES,
                    "permanent": {
                        "type": "boolean",
                        "description": "If true, permanently deletes the email instead of just moving to trash.",
                    },
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "permanent_delete_email",
            "description": "Permanently delete one or more emails so they cannot be recovered.",
            "parameters": {
                "type": "object",
                "properties": _TARGETING_PROPERTIES,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "move_to_spam",
            "description": "Move one or more emails to the Spam folder.",
            "parameters": {
                "type": "object",
                "properties": _TARGETING_PROPERTIES,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "restore_to_inbox",
            "description": "Restore/move one or more emails from Trash, Archive, or Spam back to the Inbox.",
            "parameters": {
                "type": "object",
                "properties": _TARGETING_PROPERTIES,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "snooze_email",
            "description": "Snooze one or more emails so they reappear in the inbox after the specified hours.",
            "parameters": {
                "type": "object",
                "properties": {
                    **_TARGETING_PROPERTIES,
                    "hours": {
                        "type": "integer",
                        "description": "Number of hours to snooze for (default 24).",
                    },
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "unsnooze_email",
            "description": "Unsnooze one or more snoozed emails so they return to the active inbox immediately.",
            "parameters": {
                "type": "object",
                "properties": _TARGETING_PROPERTIES,
            },
        },
    },

    # 3. Whole Inbox / Bulk Folder Actions
    {
        "type": "function",
        "function": {
            "name": "mark_all_read",
            "description": "Mark all unread emails across the entire inbox as read.",
            "parameters": _EMPTY_OBJECT_SCHEMA,
        },
    },
    {
        "type": "function",
        "function": {
            "name": "mark_all_unread",
            "description": "Mark all read emails in the entire inbox as unread.",
            "parameters": _EMPTY_OBJECT_SCHEMA,
        },
    },
    {
        "type": "function",
        "function": {
            "name": "mark_all_starred",
            "description": "Star every email in the entire inbox.",
            "parameters": _EMPTY_OBJECT_SCHEMA,
        },
    },
    {
        "type": "function",
        "function": {
            "name": "mark_all_unstarred",
            "description": "Unstar every starred email in the entire inbox.",
            "parameters": _EMPTY_OBJECT_SCHEMA,
        },
    },
    {
        "type": "function",
        "function": {
            "name": "archive_all_read",
            "description": "Archive all read emails in the inbox to clean up the inbox.",
            "parameters": _EMPTY_OBJECT_SCHEMA,
        },
    },
    {
        "type": "function",
        "function": {
            "name": "empty_trash",
            "description": "Permanently delete all emails currently in the Trash folder.",
            "parameters": _EMPTY_OBJECT_SCHEMA,
        },
    },

    # 4. Composing, Sending, Replying & Forwarding
    {
        "type": "function",
        "function": {
            "name": "send_email",
            "description": "Compose and send a brand new email to specified recipients.",
            "parameters": {
                "type": "object",
                "properties": {
                    "to": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "List of recipient email addresses.",
                    },
                    "cc": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "Optional list of CC email addresses.",
                    },
                    "subject": {
                        "type": "string",
                        "description": "Subject line of the email.",
                    },
                    "body": {
                        "type": "string",
                        "description": "Complete plain text body of the email.",
                    },
                    "mailbox_id": {
                        "type": "string",
                        "description": "Optional mailbox ID to send from.",
                    },
                },
                "required": ["to", "subject", "body"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "draft_email",
            "description": "Create and prepare a new email draft without sending it yet.",
            "parameters": {
                "type": "object",
                "properties": {
                    "to": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "List of recipient email addresses.",
                    },
                    "cc": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "Optional list of CC email addresses.",
                    },
                    "subject": {
                        "type": "string",
                        "description": "Subject of the email.",
                    },
                    "body": {
                        "type": "string",
                        "description": "Complete plain text body of the draft.",
                    },
                    "mailbox_id": {
                        "type": "string",
                        "description": "Optional mailbox ID.",
                    },
                },
                "required": ["to", "subject", "body"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "send_reply",
            "description": "Send a reply to an existing email conversation.",
            "parameters": {
                "type": "object",
                "properties": {
                    "email_id": {
                        "type": "string",
                        "description": "The unique database ID of the email to reply to.",
                    },
                    "from_email": {
                        "type": "string",
                        "description": "Sender email if email_id is not specified.",
                    },
                    "subject": {
                        "type": "string",
                        "description": "Subject filter if email_id is not specified.",
                    },
                    "body": {
                        "type": "string",
                        "description": "Complete plain text reply body.",
                    },
                    "cc": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "Optional CC recipients.",
                    },
                },
                "required": ["body"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "reply_all",
            "description": "Send a reply to all recipients on an existing email thread.",
            "parameters": {
                "type": "object",
                "properties": {
                    "email_id": {
                        "type": "string",
                        "description": "The unique database ID of the email thread.",
                    },
                    "from_email": {
                        "type": "string",
                        "description": "Sender email if email_id is not specified.",
                    },
                    "subject": {
                        "type": "string",
                        "description": "Subject filter if email_id is not specified.",
                    },
                    "body": {
                        "type": "string",
                        "description": "Complete plain text reply body.",
                    },
                },
                "required": ["body"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "forward_email",
            "description": "Forward an existing email thread to new recipients.",
            "parameters": {
                "type": "object",
                "properties": {
                    "email_id": {
                        "type": "string",
                        "description": "The unique database ID of the email to forward.",
                    },
                    "from_email": {
                        "type": "string",
                        "description": "Sender email filter if email_id is not specified.",
                    },
                    "subject": {
                        "type": "string",
                        "description": "Subject filter if email_id is not specified.",
                    },
                    "to": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "List of recipient email addresses to forward to.",
                    },
                    "cc": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "Optional CC email addresses.",
                    },
                    "body": {
                        "type": "string",
                        "description": "Optional accompanying note/message text.",
                    },
                },
                "required": ["to"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "draft_reply",
            "description": "Create an AI-written draft reply to an email using drafting instructions.",
            "parameters": {
                "type": "object",
                "properties": {
                    "email_id": {
                        "type": "string",
                        "description": "The unique database ID of the email.",
                    },
                    "from_email": {
                        "type": "string",
                        "description": "Sender email filter if email_id is not specified.",
                    },
                    "subject": {
                        "type": "string",
                        "description": "Subject filter if email_id is not specified.",
                    },
                    "instructions": {
                        "type": "string",
                        "description": "Instructions or key points for drafting the reply.",
                    },
                },
            },
        },
    },

    # 5. Open, Search & Follow-Up Tracker
    {
        "type": "function",
        "function": {
            "name": "open_email",
            "description": "Open a specific email and mark it as read.",
            "parameters": {
                "type": "object",
                "properties": _TARGETING_PROPERTIES,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "open_latest_email",
            "description": "Open the most recent email matching optional filters.",
            "parameters": {
                "type": "object",
                "properties": _TARGETING_PROPERTIES,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_emails",
            "description": "Search across the user's emails by query or keywords.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "Search query text.",
                    },
                    "mailbox_id": {
                        "type": "string",
                        "description": "Optional mailbox ID.",
                    },
                    "limit": {
                        "type": "integer",
                        "description": "Max emails to return (default 10).",
                    },
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_emails",
            "description": "Fetch a filtered list of emails from a folder.",
            "parameters": {
                "type": "object",
                "properties": _TARGETING_PROPERTIES,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_follow_ups",
            "description": "Find unanswered incoming emails waiting for a reply or follow-up from the user.",
            "parameters": {
                "type": "object",
                "properties": {
                    "days": {
                        "type": "integer",
                        "description": "Minimum days since the email was received without reply (default: 1).",
                    },
                    "limit": {
                        "type": "integer",
                        "description": "Maximum number of follow-ups to return (default: 10).",
                    },
                },
            },
        },
    },

    # 6. Calendar & Meetings Management
    {
        "type": "function",
        "function": {
            "name": "create_meeting",
            "description": "Schedule and create a new meeting or event on the user's calendar.",
            "parameters": {
                "type": "object",
                "properties": {
                    "title": {
                        "type": "string",
                        "description": "Title of the meeting.",
                    },
                    "start": {
                        "type": "string",
                        "description": "Meeting start time in ISO-8601 format (e.g. 2026-11-25T15:00:00Z).",
                    },
                    "end": {
                        "type": "string",
                        "description": "Meeting end time in ISO-8601 format (defaults to 1 hour after start if omitted).",
                    },
                    "location": {
                        "type": "string",
                        "description": "Optional physical location or room.",
                    },
                    "meeting_link": {
                        "type": "string",
                        "description": "Optional video call URL (Zoom, Google Meet, Teams, etc.).",
                    },
                    "attendees": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "Optional list of attendee names or email addresses.",
                    },
                    "notes": {
                        "type": "string",
                        "description": "Optional agenda or meeting notes.",
                    },
                },
                "required": ["title", "start"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "update_meeting",
            "description": "Update or reschedule an existing meeting on the user's calendar.",
            "parameters": {
                "type": "object",
                "properties": {
                    "meeting_id": {
                        "type": "string",
                        "description": "ID of the meeting to update (from CALENDAR MEETINGS context).",
                    },
                    "current_title": {
                        "type": "string",
                        "description": "Current title of the meeting if meeting_id is unknown.",
                    },
                    "title": {
                        "type": "string",
                        "description": "New title for the meeting.",
                    },
                    "start": {
                        "type": "string",
                        "description": "New start time in ISO-8601 format.",
                    },
                    "end": {
                        "type": "string",
                        "description": "New end time in ISO-8601 format.",
                    },
                    "location": {
                        "type": "string",
                        "description": "Updated location.",
                    },
                    "meeting_link": {
                        "type": "string",
                        "description": "Updated video call link.",
                    },
                    "attendees": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "Updated list of attendees.",
                    },
                    "notes": {
                        "type": "string",
                        "description": "Updated meeting notes.",
                    },
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "delete_meeting",
            "description": "Cancel and delete a meeting from the user's calendar.",
            "parameters": {
                "type": "object",
                "properties": {
                    "meeting_id": {
                        "type": "string",
                        "description": "ID of the meeting to delete.",
                    },
                    "title": {
                        "type": "string",
                        "description": "Title of the meeting to delete if meeting_id is not provided.",
                    },
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "add_email_meeting_to_calendar",
            "description": "Accept/add an AI-detected meeting invitation from an email onto the calendar.",
            "parameters": {
                "type": "object",
                "properties": {
                    "email_id": {
                        "type": "string",
                        "description": "The ID of the email containing the detected meeting.",
                    },
                    "from_email": {
                        "type": "string",
                        "description": "Sender email if email_id is not specified.",
                    },
                    "subject": {
                        "type": "string",
                        "description": "Subject of the email if email_id is not specified.",
                    },
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "dismiss_meeting_suggestion",
            "description": "Dismiss an AI-detected meeting suggestion from an email.",
            "parameters": {
                "type": "object",
                "properties": {
                    "email_id": {
                        "type": "string",
                        "description": "The ID of the email whose meeting suggestion should be dismissed.",
                    },
                    "from_email": {
                        "type": "string",
                        "description": "Sender email if email_id is not specified.",
                    },
                    "subject": {
                        "type": "string",
                        "description": "Subject of the email if email_id is not specified.",
                    },
                },
            },
        },
    },

    # 7. Mailbox Sync & AI Classification
    {
        "type": "function",
        "function": {
            "name": "sync_mailboxes",
            "description": "Synchronize and fetch the latest emails from the user's connected email accounts right now.",
            "parameters": {
                "type": "object",
                "properties": {
                    "mailbox_id": {
                        "type": "string",
                        "description": "Optional specific mailbox ID to sync (omit to sync all connected mailboxes).",
                    },
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "relabel_inbox",
            "description": "Re-run AI classification to assign labels and priorities to all inbox emails.",
            "parameters": {
                "type": "object",
                "properties": {},
            },
        },
    },

    # 8. App Settings, AI Label Rules, User Preferences & Feedback
    {
        "type": "function",
        "function": {
            "name": "update_settings",
            "description": "Update user preferences, assistant settings, sync intervals, or drafting tone.",
            "parameters": {
                "type": "object",
                "properties": {
                    "auto_sync_minutes": {
                        "type": "integer",
                        "enum": [0, 5, 15, 30, 60, 180, 360, 720, 1440],
                        "description": "Background auto-sync interval in minutes (0 to disable).",
                    },
                    "daily_briefing": {
                        "type": "boolean",
                        "description": "Enable or disable the daily email briefing.",
                    },
                    "critical_alerts": {
                        "type": "boolean",
                        "description": "Enable or disable urgent/critical email alerts.",
                    },
                    "ai_suggestions": {
                        "type": "boolean",
                        "description": "Enable or disable dashboard AI suggestions.",
                    },
                    "auto_labeling": {
                        "type": "boolean",
                        "description": "Enable or disable automatic AI email labeling.",
                    },
                    "thread_summaries": {
                        "type": "boolean",
                        "description": "Enable or disable conversation thread summaries.",
                    },
                    "occupation": {
                        "type": "string",
                        "description": "User's occupation or role (e.g. 'Software Engineer', 'Founder').",
                    },
                    "important_emails_notes": {
                        "type": "string",
                        "description": "Notes on which emails or senders are most important to the user.",
                    },
                    "draft_style_notes": {
                        "type": "string",
                        "description": "User's preferred email writing/drafting tone and style.",
                    },
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "create_label_rule",
            "description": "Create a new custom AI auto-labeling rule in settings.",
            "parameters": {
                "type": "object",
                "properties": {
                    "name": {
                        "type": "string",
                        "description": "Name of the label (e.g. 'Invoices', 'Clients', 'Urgent').",
                    },
                    "instruction": {
                        "type": "string",
                        "description": "Instruction describing which emails should get this label.",
                    },
                    "color": {
                        "type": "string",
                        "description": "Hex color code for the label (e.g. '#3b82f6').",
                    },
                },
                "required": ["name", "instruction"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "delete_label_rule",
            "description": "Delete an existing custom AI auto-labeling rule by name.",
            "parameters": {
                "type": "object",
                "properties": {
                    "name": {
                        "type": "string",
                        "description": "Name of the label rule to remove.",
                    },
                },
                "required": ["name"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "submit_feedback",
            "description": "Submit user feedback, a bug report, or a feature suggestion to the Smart Mail team.",
            "parameters": {
                "type": "object",
                "properties": {
                    "message": {
                        "type": "string",
                        "description": "The feedback, bug description, or feature idea.",
                    },
                    "category": {
                        "type": "string",
                        "enum": ["bug", "idea", "general"],
                        "description": "Feedback category.",
                    },
                },
                "required": ["message"],
            },
        },
    },
]
