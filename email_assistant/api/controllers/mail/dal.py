
"""Data access layer for inbox browsing and email statistics."""

from api.controllers.mail.queries import (
    ARCHIVED,
    INBOX,
    SENT,
    SPAM,
    TRASHED,
    folder_clauses,
    folder_query,
    scope,
)

from api.controllers.mail.serialization import (
    LIST_PROJECTION,
    serialize_email,
)

from api.controllers.mail.store import find_email

from database.db import (
    email_attachments_col,
    email_metadata_col,
)


# --------------------------------------------------
# Find Email Document
# --------------------------------------------------

def find_email_doc(
    user_id: str,
    email_id: str,
) -> dict | None:

    email = find_email(user_id, email_id)

    return email


# --------------------------------------------------
# Execute Email List Query
# --------------------------------------------------

def execute_list_query(
    query: dict,
    limit: int,
    offset: int,
) -> dict:

    emails = email_metadata_col()

    # Build MongoDB aggregation pipeline
    pipeline = [
        # Filter matching emails
        {
            "$match": query
        },

        # Sort newest emails first
        {
            "$sort": {
                "date": -1
            }
        },

        # Skip emails for pagination
        {
            "$skip": offset
        },

        # Limit returned emails
        {
            "$limit": limit
        },

        # Calculate total messages in each thread
        {
            "$addFields": {
                "thread_count": {
                    "$add": [
                        1,
                        {
                            "$size": {
                                "$ifNull": [
                                    "$thread_replies",
                                    [],
                                ]
                            }
                        },
                        {
                            "$size": {
                                "$ifNull": [
                                    "$sent_replies",
                                    [],
                                ]
                            }
                        },
                    ]
                }
            }
        },

        # Select fields for email listing
        {
            "$project": dict(LIST_PROJECTION)
        },
    ]

    # Execute aggregation
    docs = emails.aggregate(pipeline)

    # Format email documents
    results = []

    for doc in docs:
        results.append(
            serialize_email(doc)
        )

    # Count all matching emails
    total = emails.count_documents(query)

    return {
        "emails": results,
        "total": total,
    }


# --------------------------------------------------
# Aggregate Email Statistics
# --------------------------------------------------

def aggregate_email_stats(
    user_id: str,
    mailbox_id: str | None,
    now,
    today,
) -> dict:

    # Check whether email belongs to today
    is_today = {
        "$gte": [
            {
                "$ifNull": [
                    "$original_date",
                    "$date",
                ]
            },
            today,
        ]
    }

    # Check whether email has been replied to
    is_replied = {
        "$ne": [
            {
                "$ifNull": [
                    "$replied_at",
                    None,
                ]
            },
            None,
        ]
    }

    # Number of replies sent
    replies = {
        "$ifNull": [
            "$reply_count",
            0,
        ]
    }

    # Helper for conditional counting
    def total(condition, value=1):
        return {
            "$sum": {
                "$cond": [
                    condition,
                    value,
                    0,
                ]
            }
        }

    # Build aggregation pipeline
    pipeline = [
        # Match user's inbox emails
        {
            "$match": folder_query(
                user_id,
                "inbox",
                mailbox_id,
                now,
            )
        },

        # Calculate all email statistics
        {
            "$group": {
                "_id": None,

                # Total emails
                "grand_total": {
                    "$sum": 1
                },

                # Total unread emails
                "total_unread": total({
                    "$eq": ["$read", False]
                }),

                # Total replied emails
                "total_replied": total(
                    is_replied
                ),

                # Total replies sent
                "total_replies_sent": {
                    "$sum": replies
                },

                # Today's total emails
                "today_total": total(
                    is_today
                ),

                # Today's unread emails
                "today_unread": total({
                    "$and": [
                        is_today,
                        {"$eq": ["$read", False]},
                    ]
                }),

                # Today's replied emails
                "today_replied": total({
                    "$and": [
                        is_today,
                        is_replied,
                    ]
                }),

                # Today's replies sent
                "today_replies_sent": total(
                    is_today,
                    replies,
                ),
            }
        },
    ]

    # Execute aggregation
    rows = list(
        email_metadata_col().aggregate(pipeline)
    )

    # Return statistics or empty dictionary
    if rows:
        return rows[0]

    return {}


# --------------------------------------------------
# Aggregate Email Folder Counts
# --------------------------------------------------

def aggregate_folder_counts(
    user_id: str,
    mailbox_id: str | None,
    now,
) -> dict:

    # Emails that are not deleted or spam
    not_deleted = {
        "$not": {
            "$in": [
                "$state",
                [TRASHED, SPAM],
            ]
        }
    }

    # Check whether email is currently snoozed
    snoozed = {
        "$gt": [
            {
                "$ifNull": [
                    "$snoozed_until",
                    None,
                ]
            },
            now,
        ]
    }

    # Check whether email is in inbox and not snoozed
    in_inbox = {
        "$and": [
            {
                "$eq": [
                    "$state",
                    INBOX,
                ]
            },
            {
                "$not": snoozed
            },
        ]
    }

    # Helper to count emails matching a condition
    def total(condition):
        return {
            "$sum": {
                "$cond": [
                    condition,
                    1,
                    0,
                ]
            }
        }

    # Build MongoDB aggregation pipeline
    pipeline = [
        # Match emails belonging to the user/mailbox
        {
            "$match": scope(
                user_id,
                mailbox_id,
            )
        },

        # Count emails in each folder
        {
            "$group": {
                "_id": None,

                # All inbox emails excluding snoozed
                "inbox_total": total(
                    in_inbox
                ),

                # Unread inbox emails
                "inbox": total({
                    "$and": [
                        in_inbox,
                        {"$eq": ["$read", False]},
                    ]
                }),

                # Sent emails
                "sent": total({
                    "$eq": ["$state", SENT]
                }),

                # Trashed emails
                "trash": total({
                    "$eq": ["$state", TRASHED]
                }),

                # Spam emails
                "spam": total({
                    "$eq": ["$state", SPAM]
                }),

                # Archived emails
                "archive": total({
                    "$eq": ["$state", ARCHIVED]
                }),

                # Starred emails excluding trash and spam
                "star": total({
                    "$and": [
                        {"$eq": ["$starred", True]},
                        not_deleted,
                    ]
                }),

                # Snoozed inbox emails
                "snoozed": total({
                    "$and": [
                        {"$eq": ["$state", INBOX]},
                        snoozed,
                    ]
                }),
            }
        },
    ]

    # Execute aggregation
    rows = list(
        email_metadata_col().aggregate(pipeline)
    )

    if rows:
        return rows[0]

    return {}


# --------------------------------------------------
# Aggregate Unique Email Senders
# --------------------------------------------------

def aggregate_unique_senders(
    user_id: str,
    mailbox_id: str | None,
) -> list[dict]:

    # Get inbox filtering conditions
    clauses = folder_clauses(
        user_id,
        "inbox",
        mailbox_id,
    )

    # Exclude missing sender addresses
    clauses.append({
        "from_email": {
            "$nin": [None, ""]
        }
    })

    # Build MongoDB aggregation pipeline
    pipeline = [
        # Filter inbox emails
        {
            "$match": {
                "$and": clauses
            }
        },

        # Sort emails newest first
        {
            "$sort": {
                "date": -1
            }
        },

        # Group emails by sender address
        {
            "$group": {
                "_id": {
                    "$toLower": "$from_email"
                },

                "from_email": {
                    "$first": "$from_email"
                },

                "from_name": {
                    "$first": "$from_name"
                },

                "count": {
                    "$sum": 1
                },

                "last_date": {
                    "$first": "$date"
                },
            }
        },

        # Sort senders by number of emails
        {
            "$sort": {
                "count": -1
            }
        },
    ]

    # Execute aggregation
    rows = email_metadata_col().aggregate(
        pipeline
    )

    return list(rows)


# --------------------------------------------------
# Find Email Attachment
# --------------------------------------------------

def find_attachment(
    user_id: str,
    email_id: str,
    index: int,
) -> dict | None:

    # Verify the email belongs to the user
    email_query = {
        "_id": email_id,
        "user_id": user_id,
    }

    email = email_metadata_col().find_one(
        email_query,
        {"_id": 1},
    )

    # Return None if email does not exist
    if not email:
        return None

    # Find the requested attachment
    attachment_query = {
        "email_id": email_id,
        "index": index,
    }

    attachment = email_attachments_col().find_one(
        attachment_query
    )

    return attachment



"""Data access layer for email actions."""

from api.controllers.mail import store
from api.controllers.mail.queries import folder_clauses
from api.controllers.mailboxes.threads import THREAD_SUMMARY_FIELDS

from database.db import email_metadata_col


# --------------------------------------------------
# Find Inbox Emails to Mark Read or Unread
# --------------------------------------------------

def find_inbox_email_ids_for_mark(
    user_id: str,
    read: bool,
    mailbox_id: str | None = None,
) -> list[str]:

    # Get inbox filtering conditions
    clauses = folder_clauses(
        user_id,
        "inbox",
        mailbox_id,
    )

    # Select emails with the opposite read status
    clauses.append({
        "read": not read
    })

    # Build MongoDB query
    query = {
        "$and": clauses
    }

    # Retrieve matching email IDs
    emails = email_metadata_col().find(
        query,
        {"_id": 1},
    )

    email_ids = []

    for email in emails:
        email_ids.append(email["_id"])

    return email_ids


# --------------------------------------------------
# Update Email Fields
# --------------------------------------------------

def update_emails(
    user_id: str,
    email_ids: list[str],
    fields: dict,
) -> dict:

    result = store.update_emails(
        user_id,
        email_ids,
        fields,
    )

    return result


# --------------------------------------------------
# Delete Selected Emails
# --------------------------------------------------

def delete_emails(
    user_id: str,
    email_ids: list[str],
) -> dict:

    result = store.delete_emails(
        user_id,
        email_ids,
    )

    return result


# --------------------------------------------------
# Delete All User Emails
# --------------------------------------------------

def delete_all_emails(user_id: str) -> dict:

    result = store.delete_all_emails(
        user_id
    )

    return result


# --------------------------------------------------
# Move Emails to Another Folder
# --------------------------------------------------

def move_emails(
    user_id: str,
    email_ids: list[str],
    action: str,
) -> dict:

    result = store.move_emails(
        user_id,
        email_ids,
        action,
    )

    return result


# --------------------------------------------------
# Snooze Emails
# --------------------------------------------------

def snooze_emails(
    user_id: str,
    email_ids: list[str],
    hours: int,
) -> dict:

    result = store.snooze_emails(
        user_id,
        email_ids,
        hours,
    )

    return result


# --------------------------------------------------
# Find Single Email
# --------------------------------------------------

def find_email(
    user_id: str,
    email_id: str,
) -> dict | None:

    email = store.find_email(
        user_id,
        email_id,
    )

    return email


# --------------------------------------------------
# Remove a Reply from an Email Thread
# --------------------------------------------------

def remove_thread_reply(
    email_id: str,
    kind: str,
    replies: list,
) -> None:

    # Find email by ID
    query = {
        "_id": email_id
    }

    # Update replies and remove outdated thread summaries
    updates = {
        "$set": {
            kind: replies
        },
        "$unset": THREAD_SUMMARY_FIELDS,
    }

    # Apply update
    email_metadata_col().update_one(
        query,
        updates,
    )



"""Data access layer for sending and tracking emails."""

from api.controllers.mail.store import find_email
from api.controllers.mailboxes.threads import THREAD_SUMMARY_FIELDS

from database.db import (
    email_attachments_col,
    email_metadata_col,
)


# --------------------------------------------------
# Find Email Document
# --------------------------------------------------

def find_email_doc(
    user_id: str,
    email_id: str,
) -> dict | None:

    # Find email belonging to the user
    email = find_email(
        user_id,
        email_id,
    )

    return email


# --------------------------------------------------
# Find Email Attachments
# --------------------------------------------------

def find_attachments(email_id: str) -> list[dict]:

    # Find attachments belonging to the email
    query = {
        "email_id": email_id
    }

    # Sort attachments by index (ascending)
    attachments = email_attachments_col().find(
        query
    ).sort(
        "index",
        1,
    )

    return list(attachments)


# --------------------------------------------------
# Insert Sent Email
# --------------------------------------------------

def insert_sent_email(doc: dict) -> None:

    # Save sent email metadata in MongoDB
    email_metadata_col().insert_one(doc)


# --------------------------------------------------
# Update Email Labels
# --------------------------------------------------

def update_email_labels(
    email_id: str,
    labels: list[str],
) -> None:

    # Find email by ID
    query = {
        "_id": email_id
    }

    # Replace existing labels
    updates = {
        "$set": {
            "labels": labels
        }
    }

    email_metadata_col().update_one(
        query,
        updates,
    )


# --------------------------------------------------
# Record Sent Reply
# --------------------------------------------------

def record_reply_sent(
    email_id: str,
    sent_reply: dict,
) -> None:

    # Find original email
    query = {
        "_id": email_id
    }

    # Update email tracking information
    updates = {
        # Mark email as replied and read
        "$set": {
            "replied_at": sent_reply["date"],
            "read": True,
        },

        # Increase reply counter
        "$inc": {
            "reply_count": 1,
        },

        # Add new reply to the thread
        "$push": {
            "sent_replies": sent_reply,
        },

        # Store message ID without duplicates
        "$addToSet": {
            "thread_message_ids": sent_reply["message_id"],
        },

        # Remove cached thread summary fields
        "$unset": THREAD_SUMMARY_FIELDS,
    }

    email_metadata_col().update_one(
        query,
        updates,
    )


# --------------------------------------------------
# Insert Email Attachment
# --------------------------------------------------

def insert_email_attachment(doc: dict) -> None:

    # Save attachment in MongoDB
    email_attachments_col().insert_one(doc)
