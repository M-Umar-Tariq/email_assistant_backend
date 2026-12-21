
"""Synchronize mailbox emails from IMAP into MongoDB."""

import logging
import uuid

from concurrent.futures import Future, ThreadPoolExecutor
from datetime import datetime, timedelta, timezone

from bson import ObjectId
from pymongo.errors import DuplicateKeyError

from api.controllers.mail import bodies
from api.controllers.mail.queries import ARCHIVED, INBOX, SENT, TRASHED
from api.controllers.mailboxes import imap, threads
from api.controllers.mailboxes.enrich import enrich_new_emails
from api.controllers.mailboxes.parser import parse_message

from database.db import (
    deleted_messages_col,
    email_attachments_col,
    email_metadata_col,
    mailboxes_col,
)


# --------------------------------------------------
# Configuration
# --------------------------------------------------

logger = logging.getLogger(__name__)

FETCH_BATCH = 25
FETCH_BATCH_BYTES = 10 * 1024 * 1024
FLAG_BATCH = 500

STALE_LOCK = timedelta(minutes=15)

MAX_ATTACHMENT_BYTES = 10 * 1024 * 1024
MAX_TRASH_LOOKUPS = 50

DEFAULT_INITIAL_LIMIT = 100


class SyncError(Exception):
    pass


# ==================================================
# START MAILBOX SYNCHRONIZATION
# ==================================================

def sync_mailbox(
    user_id: str,
    mailbox_id: str,
    initial_sync: str | None = None,
    limit: int | None = None,
) -> dict:
    """Synchronize a mailbox and return the results."""

    mailbox = mailboxes_col().find_one({
        "_id": ObjectId(mailbox_id),
        "user_id": user_id,
    })

    if not mailbox:
        raise LookupError("Mailbox not found")

    # Prevent multiple active syncs
    if not _acquire_lock(mailbox):
        return {
            **_empty_result(user_id, mailbox_id),
            "skipped_reason": "already_syncing",
        }

    try:
        with imap.open_mailbox(mailbox) as client:
            sync = _MailboxSync(
                client,
                mailbox,
                user_id,
                mailbox_id,
            )

            result = sync.run(initial_sync, limit)

    except Exception as exc:
        if isinstance(exc, (imap.MailboxConnectionError, SyncError)):
            message = str(exc)
        else:
            message = f"Sync failed: {exc}"

        if not isinstance(exc, imap.MailboxConnectionError):
            logger.exception(
                "Sync of mailbox %s failed",
                mailbox_id,
            )

        _release_lock(
            mailbox["_id"],
            "error",
            {"last_sync_error": message},
        )

        raise SyncError(message) from exc

    # Finalize sync status
    cancelled = result.pop("cancelled")

    status = "cancelled" if cancelled else "synced"

    _release_lock(
        mailbox["_id"],
        status,
        {
            "last_sync_at": datetime.now(timezone.utc),
            "last_sync_error": None,
            "sync_total_fetched": 0,
            "sync_processed": 0,
        },
    )

    if cancelled:
        result["skipped_reason"] = "cancelled"

    return result


# --------------------------------------------------
# Stop Mailbox Synchronization
# --------------------------------------------------

def stop_sync(user_id: str, mailbox_id: str) -> bool:
    """Request cancellation of an active mailbox sync."""

    result = mailboxes_col().update_one(
        {
            "_id": ObjectId(mailbox_id),
            "user_id": user_id,
            "sync_status": "syncing",
        },
        {
            "$set": {
                "sync_status": "cancelled",
                "sync_started_at": None,
            },
        },
    )

    return result.modified_count > 0


# ==================================================
# SYNC LOCK MANAGEMENT
# ==================================================

def _acquire_lock(mailbox: dict) -> bool:
    """Acquire a sync lock, allowing stale locks to be replaced."""

    now = datetime.now(timezone.utc)

    query = {
        "_id": mailbox["_id"],
        "$or": [
            {"sync_status": {"$ne": "syncing"}},
            {"sync_started_at": None},
            {"sync_started_at": {"$lte": now - STALE_LOCK}},
        ],
    }

    updates = {
        "$set": {
            "sync_status": "syncing",
            "sync_started_at": now,
            "sync_total_fetched": 0,
            "sync_processed": 0,
        },
    }

    result = mailboxes_col().find_one_and_update(
        query,
        updates,
    )

    return result is not None


def _release_lock(
    mailbox_oid,
    status: str,
    extra: dict,
) -> None:
    """Release the mailbox sync lock and update its status."""

    fields = {
        "sync_status": status,
        "sync_started_at": None,
        **extra,
    }

    mailboxes_col().update_one(
        {"_id": mailbox_oid},
        {"$set": fields},
    )


def _wait_for(pending: Future | None) -> None:
    """Wait for a background enrichment task if one exists."""

    if pending is not None:
        pending.result()


def _empty_result(user_id: str, mailbox_id: str) -> dict:
    """Return an empty sync result with the current email count."""

    total = email_metadata_col().count_documents({
        "user_id": user_id,
        "mailbox_id": mailbox_id,
    })

    return {
        "synced": 0,
        "thread_replies_added": 0,
        "flags_updated": 0,
        "skipped": 0,
        "total": total,
        "total_fetched": 0,
    }


# ==================================================
# MAILBOX SYNCHRONIZATION CLASS
# ==================================================

class _MailboxSync:

    def __init__(
        self,
        client,
        mailbox: dict,
        user_id: str,
        mailbox_id: str,
    ):
        self.client = client
        self.mailbox = mailbox
        self.user_id = user_id
        self.mailbox_id = mailbox_id

        self.owner_email = (
            mailbox.get("email")
            or mailbox.get("username")
            or ""
        ).lower()

        self.emails = email_metadata_col()

        self.result = {
            "synced": 0,
            "thread_replies_added": 0,
            "flags_updated": 0,
            "skipped": 0,
        }

    # --------------------------------------------------
    # Run Synchronization
    # --------------------------------------------------

    def run(
        self,
        initial_sync: str | None,
        limit: int | None,
    ) -> dict:
        """Download new emails and refresh existing message states."""

        # Select INBOX
        folder = self.client.select_folder(
            "INBOX",
            readonly=True,
        )

        # Get all INBOX UIDs
        inbox_uids = sorted(
            int(uid)
            for uid in self.client.search(["ALL"])
        )

        # Handle server UID changes
        self._handle_uidvalidity(
            folder.get(b"UIDVALIDITY"),
            inbox_uids,
        )

        # Determine synchronization starting point
        floor = self._choose_floor(
            initial_sync,
            limit,
            inbox_uids,
            folder.get(b"UIDNEXT"),
        )

        # Find messages not already stored
        known = self._known_uids()

        new_uids = [
            uid
            for uid in inbox_uids
            if uid >= floor and uid not in known
        ]

        # Save total messages to fetch
        mailboxes_col().update_one(
            {"_id": self.mailbox["_id"]},
            {"$set": {"sync_total_fetched": len(new_uids)}},
        )

        # Download and store new emails
        cancelled = self._download(new_uids)

        if not cancelled:
            # Refresh known UIDs after downloading
            known = self._known_uids()

            existing_uids = [
                uid
                for uid in inbox_uids
                if uid in known
            ]

            self.result["flags_updated"] += self._refresh_flags(
                existing_uids
            )

            self.result["flags_updated"] += self._detect_removed(
                set(inbox_uids),
                known,
            )

        # Count all stored emails
        total = self.emails.count_documents({
            "user_id": self.user_id,
            "mailbox_id": self.mailbox_id,
        })

        return {
            **self.result,
            "total": total,
            "total_fetched": len(new_uids),
            "cancelled": cancelled,
        }

    # ==================================================
    # SYNC STARTING POINT
    # ==================================================

    def _choose_floor(
        self,
        initial_sync: str | None,
        limit: int | None,
        inbox_uids: list[int],
        uid_next,
    ) -> int:
        """Determine the earliest UID to synchronize."""

        if uid_next:
            next_uid = int(uid_next)
        elif inbox_uids:
            next_uid = inbox_uids[-1] + 1
        else:
            next_uid = 1

        if initial_sync == "all":
            floor = 0

        elif initial_sync == "only_new":
            floor = next_uid

        elif initial_sync == "last_n" and limit:
            floor = self._newest_n_floor(
                inbox_uids,
                limit,
            )

        else:
            floor = self._current_floor(
                next_uid,
                inbox_uids,
            )

        mailboxes_col().update_one(
            {"_id": self.mailbox["_id"]},
            {"$set": {"sync_floor_uid": floor}},
        )

        return floor

    @staticmethod
    def _newest_n_floor(
        inbox_uids: list[int],
        limit: int,
    ) -> int:
        """Find the starting UID for the newest N emails."""

        if len(inbox_uids) >= limit:
            return inbox_uids[-limit]

        return 0

    def _current_floor(
        self,
        next_uid: int,
        inbox_uids: list[int],
    ) -> int:
        """Determine the starting UID for an existing mailbox."""

        # Use previously stored sync floor
        if self.mailbox.get("sync_floor_uid") is not None:
            return int(self.mailbox["sync_floor_uid"])

        # New mailbox: sync the newest 100 emails
        if not self.mailbox.get("last_sync_at"):
            return self._newest_n_floor(
                inbox_uids,
                DEFAULT_INITIAL_LIMIT,
            )

        # Old sync implementation
        if self.mailbox.get("sync_uid_scope") != "new_since_uid":
            return 0

        # Find the lowest stored IMAP UID
        lowest = self.emails.find_one(
            {
                "user_id": self.user_id,
                "mailbox_id": self.mailbox_id,
                "imap_uid": {"$ne": None},
            },
            {"imap_uid": 1},
            sort=[("imap_uid", 1)],
        )

        if lowest:
            return int(lowest["imap_uid"])

        last_uid = (
            self.mailbox.get("imap_last_seen_max_uid")
            or next_uid - 1
        )

        return int(last_uid) + 1

    # --------------------------------------------------
    # Handle UIDVALIDITY Changes
    # --------------------------------------------------

    def _handle_uidvalidity(
        self,
        uidvalidity,
        inbox_uids: list[int],
    ) -> None:
        """Reset stored UIDs if the IMAP server changes UIDVALIDITY."""

        if uidvalidity is None:
            return

        stored = self.mailbox.get("imap_uidvalidity")

        updates = {
            "imap_uidvalidity": int(uidvalidity)
        }

        # Detect UIDVALIDITY change
        if stored is not None and int(stored) != int(uidvalidity):

            scope = {
                "user_id": self.user_id,
                "mailbox_id": self.mailbox_id,
            }

            known_count = self.emails.count_documents({
                **scope,
                "imap_uid": {"$ne": None},
            })

            # Clear old message UIDs
            self.emails.update_many(
                scope,
                {
                    "$set": {
                        "imap_uid": None,
                        "thread_uids": [],
                    }
                },
            )

            # Clear deleted-message UIDs
            deleted_messages_col().update_many(
                scope,
                {"$set": {"imap_uid": None}},
            )

            # Recalculate synchronization floor
            if self.mailbox.get("sync_floor_uid"):

                if 0 < known_count <= len(inbox_uids):
                    floor = inbox_uids[-known_count]
                else:
                    floor = 0

                updates["sync_floor_uid"] = floor
                self.mailbox["sync_floor_uid"] = floor

        mailboxes_col().update_one(
            {"_id": self.mailbox["_id"]},
            {"$set": updates},
        )

    # --------------------------------------------------
    # Find Previously Stored UIDs
    # --------------------------------------------------

    def _known_uids(self) -> set[int]:
        """Collect stored email, thread, and deleted-message UIDs."""

        scope = {
            "user_id": self.user_id,
            "mailbox_id": self.mailbox_id,
        }

        known: set[int] = set()

        # Find emails containing IMAP UIDs or thread UIDs
        cursor = self.emails.find(
            {
                **scope,
                "$or": [
                    {"imap_uid": {"$ne": None}},
                    {"thread_uids.0": {"$exists": True}},
                ],
            },
            {
                "imap_uid": 1,
                "thread_uids": 1,
            },
        )

        for doc in cursor:

            if doc.get("imap_uid") is not None:
                known.add(int(doc["imap_uid"]))

            for uid in doc.get("thread_uids") or []:
                known.add(int(uid))

        # Include UIDs for previously deleted messages
        deleted_cursor = deleted_messages_col().find(
            {
                **scope,
                "imap_uid": {"$ne": None},
            },
            {"imap_uid": 1},
        )

        for doc in deleted_cursor:
            known.add(int(doc["imap_uid"]))

        return known

    # ==================================================
    # DOWNLOAD EMAILS
    # ==================================================

    def _message_sizes(
        self,
        uids: list[int],
    ) -> dict[int, int]:
        """Retrieve message sizes for efficient batch downloading."""

        sizes: dict[int, int] = {}

        for start in range(0, len(uids), FLAG_BATCH):

            chunk = uids[start:start + FLAG_BATCH]

            try:
                fetched = self.client.fetch(
                    chunk,
                    ["RFC822.SIZE"],
                )

                for uid, data in fetched.items():
                    sizes[int(uid)] = int(
                        data.get(b"RFC822.SIZE") or 0
                    )

            except Exception as exc:
                logger.info(
                    "Could not read message sizes: %s",
                    exc,
                )

        return sizes

    # --------------------------------------------------
    # Create Download Batches
    # --------------------------------------------------

    def _batches(
        self,
        uids: list[int],
    ) -> list[list[int]]:
        """Group messages by count and total estimated bytes."""

        sizes = self._message_sizes(uids)

        batches: list[list[int]] = []
        current: list[int] = []
        current_bytes = 0

        for uid in uids:

            size = sizes.get(uid, 0)

            batch_full = len(current) >= FETCH_BATCH

            bytes_exceeded = (
                current_bytes + size > FETCH_BATCH_BYTES
            )

            if current and (batch_full or bytes_exceeded):
                batches.append(current)
                current = []
                current_bytes = 0

            current.append(uid)
            current_bytes += size

        if current:
            batches.append(current)

        return batches

    # --------------------------------------------------
    # Download and Process Batches
    # --------------------------------------------------

    def _download(self, uids: list[int]) -> bool:
        """Download emails while running enrichment in a worker thread.

        Returns True when synchronization is cancelled.
        """

        processed = 0
        pending: Future | None = None

        with ThreadPoolExecutor(
            max_workers=1,
            thread_name_prefix="sync-enrich",
        ) as enricher:

            for batch in self._batches(uids):

                # Check cancellation before each batch
                if self._cancelled():
                    _wait_for(pending)
                    return True

                # Fetch and save email metadata
                new_docs, calendar_texts, html_rows = (
                    self._fetch_and_store(batch)
                )

                # Save HTML email bodies
                bodies.save_many(html_rows)

                # Complete previous enrichment before starting another
                _wait_for(pending)

                # Enrich current batch in background
                pending = enricher.submit(
                    self._enrich,
                    new_docs,
                    calendar_texts,
                )

                processed += len(batch)

                # Update sync progress and refresh lock timestamp
                mailboxes_col().update_one(
                    {"_id": self.mailbox["_id"]},
                    {
                        "$set": {
                            "sync_processed": processed,
                            "sync_started_at": datetime.now(timezone.utc),
                        }
                    },
                )

            # Complete final enrichment task
            _wait_for(pending)

        return False

    # --------------------------------------------------
    # Fetch and Store Emails
    # --------------------------------------------------

    def _fetch_and_store(
        self,
        batch: list[int],
    ) -> tuple[list[dict], dict[str, str], list[dict]]:
        """Fetch a batch and store new messages."""

        try:
            fetched = self.client.fetch(
                batch,
                ["BODY.PEEK[]", "FLAGS"],
            )

        except Exception as exc:
            logger.warning(
                "IMAP fetch of %d messages failed: %s",
                len(batch),
                exc,
            )

            self.result["skipped"] += len(batch)

            return [], {}, []

        new_docs: list[dict] = []
        calendar_texts: dict[str, str] = {}
        html_rows: list[dict] = []

        for uid in batch:

            data = fetched.get(uid)

            if not data or not data.get(b"BODY[]"):
                continue

            try:
                doc, parsed = self._store(
                    uid,
                    data[b"BODY[]"],
                    data.get(b"FLAGS") or (),
                )

            except Exception as exc:
                logger.warning(
                    "Skipping UID %s: %s",
                    uid,
                    exc,
                )

                self.result["skipped"] += 1
                continue

            if doc:
                new_docs.append(doc)

                calendar_texts[doc["_id"]] = parsed["calendar_text"]

                html_rows.append({
                    "email_id": doc["_id"],
                    "user_id": self.user_id,
                    "mailbox_id": self.mailbox_id,
                    "message_id": doc["message_id"],
                    "html": parsed["body_html"],
                })

        return new_docs, calendar_texts, html_rows

    # --------------------------------------------------
    # Run AI Enrichment
    # --------------------------------------------------

    def _enrich(
        self,
        new_docs: list[dict],
        calendar_texts: dict[str, str],
    ) -> None:
        """Apply labels, priority, meeting detection, and vector indexing."""

        try:
            enrich_new_emails(
                self.user_id,
                new_docs,
                calendar_texts,
            )

        except Exception as exc:
            logger.warning(
                "Enrichment failed: %s",
                exc,
            )

    # ==================================================
    # STORE INDIVIDUAL EMAIL
    # ==================================================

    def _store(
        self,
        uid: int,
        raw: bytes,
        flags,
    ) -> tuple[dict | None, dict]:
        """Store one message and return the new document and parsed data."""

        # Parse the raw email
        parsed = parse_message(
            raw,
            fallback_id=f"<uid-{uid}@{self.mailbox_id}>",
        )

        message_id = parsed["message_id"]

        scope = {
            "user_id": self.user_id,
            "mailbox_id": self.mailbox_id,
        }

        # Check whether the email was previously deleted
        deleted_query = {
            **scope,
            "message_id": message_id,
        }

        if deleted_messages_col().find_one(deleted_query):

            deleted_messages_col().update_one(
                deleted_query,
                {"$set": {"imap_uid": uid}},
            )

            return None, parsed

        # Find an existing email with the same Message-ID
        existing = self.emails.find_one(
            {
                **scope,
                "message_id": {
                    "$in": threads.message_id_variants(message_id)
                },
            },
            {"state": 1},
        )

        if existing:

            # Update the UID of an existing message
            restored = {
                "imap_uid": uid
            }

            if existing.get("state") != SENT:
                restored["state"] = INBOX

            self.emails.update_one(
                {"_id": existing["_id"]},
                {"$set": restored},
            )

            return None, parsed

        # Check if this email belongs to an existing thread
        parent = threads.find_parent(
            self.user_id,
            self.mailbox_id,
            parsed,
        )

        if parent:

            attached = threads.attach_reply(
                parent,
                parsed,
                uid,
                self.owner_email,
            )

            if attached:
                self.result["thread_replies_added"] += 1

            return None, parsed

        # Build a new email document
        doc = self._new_email_doc(
            uid,
            parsed,
            flags,
        )

        # Save email metadata
        try:
            self.emails.insert_one(doc)

        except DuplicateKeyError:
            return None, parsed

        # Save attachment data
        self._store_attachments(
            doc["_id"],
            parsed["attachments"],
        )

        self.result["synced"] += 1

        return doc, parsed

    # --------------------------------------------------
    # Build Email Document
    # --------------------------------------------------

    def _new_email_doc(
        self,
        uid: int,
        parsed: dict,
        flags,
    ) -> dict:
        """Prepare a new MongoDB email document."""

        date = parsed["date"] or datetime.now(timezone.utc)

        attachments = parsed["attachments"]

        replied = imap.ANSWERED in flags

        # Prepare attachment metadata
        attachment_metadata = []

        for attachment in attachments:
            attachment_metadata.append({
                "filename": attachment["filename"],
                "content_type": attachment["content_type"],
                "size": attachment["size"],
                "has_text": bool(attachment["text"]),
            })

        # Combine extracted attachment text
        attachment_parts = []

        for attachment in attachments:

            if attachment["text"]:
                attachment_parts.append(
                    f"[{attachment['filename']}]\n{attachment['text']}"
                )

        attachment_text = "\n\n---\n\n".join(
            attachment_parts
        )[:32000]

        return {
            "_id": str(uuid.uuid4()),

            "user_id": self.user_id,
            "mailbox_id": self.mailbox_id,
            "imap_uid": uid,

            "message_id": parsed["message_id"],
            "in_reply_to": parsed["in_reply_to"],
            "references": parsed["references"],
            "thread_id": (
                parsed["references"] or [parsed["message_id"]]
            )[0],

            "subject": parsed["subject"],
            "from_name": parsed["from_name"],
            "from_email": parsed["from_email"],
            "to": parsed["to"],
            "cc": parsed["cc"],

            "date": date,
            "original_date": date,

            "preview": parsed["preview"],
            "body_text": parsed["body_text"],

            "has_attachment": bool(attachments),
            "attachments": attachment_metadata,
            "attachment_text": attachment_text,

            "read": imap.SEEN in flags,
            "starred": imap.FLAGGED in flags,

            "replied_at": date.isoformat() if replied else None,
            "reply_count": 1 if replied else 0,

            "labels": [],
            "priority": "medium",
            "snoozed_until": None,

            "state": INBOX,
            "previous_state": INBOX,

            "thread_replies": [],
            "sent_replies": [],
            "thread_message_ids": [],
            "thread_uids": [],

            "created_at": datetime.now(timezone.utc),
        }

    # ==================================================
    # STORE EMAIL ATTACHMENTS
    # ==================================================

    def _store_attachments(
        self,
        email_id: str,
        attachments: list[dict],
    ) -> None:
        """Store attachments smaller than the configured size limit."""

        for index, attachment in enumerate(attachments):

            if attachment["size"] > MAX_ATTACHMENT_BYTES:
                continue

            try:
                self._save_attachment(
                    email_id,
                    index,
                    attachment,
                )

            except Exception as exc:
                logger.warning(
                    "Could not store attachment %s of email %s: %s",
                    index,
                    email_id,
                    exc,
                )

    def _save_attachment(
        self,
        email_id: str,
        index: int,
        attachment: dict,
    ) -> None:
        """Save or update attachment data in MongoDB."""

        fields = {
            "email_id": email_id,
            "user_id": self.user_id,
            "mailbox_id": self.mailbox_id,
            "index": index,
            "filename": attachment["filename"],
            "content_type": attachment["content_type"],
            "size": attachment["size"],
            "data_b64": attachment["data_b64"],
        }

        email_attachments_col().update_one(
            {
                "email_id": email_id,
                "index": index,
            },
            {"$set": fields},
            upsert=True,
        )

    # ==================================================
    # REFRESH EMAIL FLAGS
    # ==================================================

    def _refresh_flags(
        self,
        uids: list[int],
    ) -> int:
        """Update stored read, starred, and replied states from IMAP."""

        flags_by_uid: dict[int, tuple] = {}

        # Fetch IMAP flags in batches
        for start in range(0, len(uids), FLAG_BATCH):

            batch = uids[start:start + FLAG_BATCH]

            try:
                fetched = self.client.fetch(
                    batch,
                    ["FLAGS"],
                )

                for uid, data in fetched.items():
                    flags_by_uid[int(uid)] = (
                        data.get(b"FLAGS") or ()
                    )

            except Exception as exc:
                logger.warning(
                    "IMAP FLAGS fetch failed: %s",
                    exc,
                )

        if not flags_by_uid:
            return 0

        now = datetime.now(timezone.utc)
        updated = 0

        # Find stored emails matching fetched UIDs
        cursor = self.emails.find(
            {
                "user_id": self.user_id,
                "mailbox_id": self.mailbox_id,
                "imap_uid": {
                    "$in": list(flags_by_uid)
                },
            },
            {
                "imap_uid": 1,
                "thread_uids": 1,
                "read": 1,
                "starred": 1,
                "replied_at": 1,
                "date": 1,
                "reply_count": 1,
                "flags_pending_until": 1,
            },
        )

        for doc in cursor:

            # Skip messages with pending local flag changes
            pending_until = doc.get("flags_pending_until")

            if pending_until and pending_until > now:
                continue

            # Collect flags for this email and its thread
            related_uids = [
                doc["imap_uid"],
                *(doc.get("thread_uids") or []),
            ]

            message_flags = [
                flags_by_uid[uid]
                for uid in related_uids
                if uid in flags_by_uid
            ]

            changes: dict = {}

            # A thread is read only when all its messages are read
            is_read = all(
                imap.SEEN in flags
                for flags in message_flags
            )

            # A thread is starred when any message is starred
            is_starred = any(
                imap.FLAGGED in flags
                for flags in message_flags
            )

            if doc.get("read") != is_read:
                changes["read"] = is_read

            if doc.get("starred") != is_starred:
                changes["starred"] = is_starred

            # Detect replies from IMAP Answered flag
            if (
                imap.ANSWERED in flags_by_uid[doc["imap_uid"]]
                and not doc.get("replied_at")
            ):
                changes["replied_at"] = (
                    doc.get("date") or now
                ).isoformat()

                changes["reply_count"] = max(
                    1,
                    int(doc.get("reply_count") or 0),
                )

            # Save changed fields
            if changes:
                self.emails.update_one(
                    {"_id": doc["_id"]},
                    {"$set": changes},
                )

                updated += 1

        return updated

    # ==================================================
    # DETECT EMAILS REMOVED FROM INBOX
    # ==================================================

    def _detect_removed(
        self,
        inbox_uids: set[int],
        known: set[int],
    ) -> int:
        """Update messages that are no longer present in INBOX."""

        removed = known - inbox_uids

        if not removed:
            return 0

        scope = {
            "user_id": self.user_id,
            "mailbox_id": self.mailbox_id,
        }

        removed_list = list(removed)

        # Remove missing UIDs from email threads
        self.emails.update_many(
            {
                **scope,
                "thread_uids": {
                    "$in": removed_list
                },
            },
            {
                "$pull": {
                    "thread_uids": {
                        "$in": removed_list
                    }
                }
            },
        )

        # Clear UIDs of deleted messages
        deleted_messages_col().update_many(
            {
                **scope,
                "imap_uid": {
                    "$in": removed_list
                },
            },
            {"$set": {"imap_uid": None}},
        )

        # Find messages whose primary UID disappeared
        docs = list(
            self.emails.find(
                {
                    **scope,
                    "imap_uid": {
                        "$in": removed_list
                    },
                },
                {
                    "message_id": 1,
                    "state": 1,
                },
            )
        )

        # Identify emails currently visible in INBOX
        visible = [
            doc
            for doc in docs
            if doc.get("state") == INBOX
        ]

        visible_ids = {
            doc["_id"]
            for doc in visible
        }

        # Check a limited number of emails in Trash
        message_ids = [
            doc["message_id"]
            for doc in visible[:MAX_TRASH_LOOKUPS]
        ]

        in_trash = self._message_ids_in_trash(
            message_ids
        )

        # Update message states
        for doc in docs:

            changes: dict = {
                "imap_uid": None
            }

            if doc["_id"] in visible_ids:

                if doc["message_id"] in in_trash:
                    changes["state"] = TRASHED
                else:
                    changes["state"] = ARCHIVED

                changes["previous_state"] = INBOX

            self.emails.update_one(
                {"_id": doc["_id"]},
                {"$set": changes},
            )

        return len(visible)

    # --------------------------------------------------
    # Check Whether Messages Are in Trash
    # --------------------------------------------------

    def _message_ids_in_trash(
        self,
        message_ids: list[str],
    ) -> set[str]:
        """Find which Message-IDs are present in the Trash folder."""

        if not message_ids:
            return set()

        found: set[str] = set()

        try:
            trash = imap.resolve_folder(
                self.client,
                "trash",
            )

            if trash:

                self.client.select_folder(
                    trash,
                    readonly=True,
                )

                for message_id in message_ids:

                    uids = imap.find_uids(
                        self.client,
                        [message_id],
                    )

                    if uids:
                        found.add(message_id)

        except Exception as exc:
            logger.info(
                "Trash lookup failed: %s",
                exc,
            )

        finally:
            # Return to INBOX after checking Trash
            self.client.select_folder(
                "INBOX",
                readonly=True,
            )

        return found

    # --------------------------------------------------
    # Check Sync Cancellation
    # --------------------------------------------------

    def _cancelled(self) -> bool:
        """Check whether sync was cancelled or mailbox is missing."""

        doc = mailboxes_col().find_one(
            {"_id": self.mailbox["_id"]},
            {"sync_status": 1},
        )

        return (
            not doc
            or doc.get("sync_status") == "cancelled"
        )
