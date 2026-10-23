"""One-time migration for mailboxes synced by earlier versions.

Moves email content into its final place:
  * bodies kept in Qdrant payloads  -> MongoDB `email_metadata`
  * HTML stored inside the metadata -> the separate `email_bodies` collection

Usage:  python manage.py migrate_email_content
Safe to run repeatedly; already-migrated emails are skipped.
"""

from django.core.management.base import BaseCommand

from api.emails import bodies
from api.emails.store import find_email
from database.db import email_metadata_col

BATCH_LOG_EVERY = 200


class Command(BaseCommand):
    help = "Migrate legacy email content into its current storage layout."

    def handle(self, *args, **options):
        self._pull_bodies_from_qdrant()
        self._move_html_out_of_metadata()

    def _pull_bodies_from_qdrant(self) -> None:
        pending = email_metadata_col().find({"body_text": {"$exists": False}}, {"user_id": 1})
        migrated = 0
        for doc in pending:
            find_email(doc["user_id"], doc["_id"])  # migrates the document as a side effect
            migrated += 1
            if migrated % BATCH_LOG_EVERY == 0:
                self.stdout.write(f"  pulled {migrated} bodies from Qdrant...")
        self.stdout.write(self.style.SUCCESS(f"Bodies pulled from Qdrant: {migrated}"))

    def _move_html_out_of_metadata(self) -> None:
        col = email_metadata_col()
        moved = 0
        while True:
            batch = list(col.find(
                {"body_html": {"$exists": True}},
                {"user_id": 1, "mailbox_id": 1, "message_id": 1, "body_html": 1, "thread_replies": 1},
            ).limit(200))
            if not batch:
                break
            rows = []
            for doc in batch:
                rows.append({
                    "email_id": doc["_id"],
                    "user_id": doc["user_id"],
                    "mailbox_id": doc["mailbox_id"],
                    "message_id": doc.get("message_id", ""),
                    "html": doc.get("body_html") or "",
                })
                for reply in doc.get("thread_replies") or []:
                    rows.append({
                        "email_id": doc["_id"],
                        "user_id": doc["user_id"],
                        "mailbox_id": doc["mailbox_id"],
                        "message_id": reply.get("message_id", ""),
                        "html": reply.get("body_html") or "",
                    })
            bodies.save_many([row for row in rows if row["message_id"]])
            ids = [doc["_id"] for doc in batch]
            col.update_many({"_id": {"$in": ids}}, {"$unset": {"body_html": ""}})
            # The array-path unset is only valid on documents that actually have replies.
            col.update_many(
                {"_id": {"$in": ids}, "thread_replies.0": {"$exists": True}},
                {"$unset": {"thread_replies.$[].body_html": ""}},
            )
            moved += len(batch)
            self.stdout.write(f"  moved HTML for {moved} emails...")
        self.stdout.write(self.style.SUCCESS(f"HTML bodies moved out of metadata: {moved}"))
