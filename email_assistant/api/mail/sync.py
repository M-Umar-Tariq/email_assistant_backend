"""INBOX synchronisation for one mailbox.

Each run:
1. Lists every UID in INBOX.
2. Downloads only UIDs we have never stored (and that are >= the mailbox's `sync_floor_uid`),
   oldest first so a reply's parent conversation always exists before the reply.
3. Refreshes read / starred / answered flags of messages we already have (FLAGS only).
4. Detects messages that left INBOX on the server (archived or deleted elsewhere).

`sync_floor_uid` implements the user's initial-sync choice: "all" (0), "last_n"
(UID of the n-th newest message) or "only_new" (next UID, i.e. nothing old).
"""

import logging
import uuid
from concurrent.futures import Future, ThreadPoolExecutor
from datetime import datetime, timedelta, timezone

from bson import ObjectId
from pymongo.errors import DuplicateKeyError

from api.emails import bodies
from api.emails.queries import ARCHIVED, INBOX, SENT, TRASHED
from api.mail import imap, threads
from api.mail.enrich import enrich_new_emails
from api.mail.parser import parse_message
from database.db import deleted_messages_col, email_attachments_col, email_metadata_col, mailboxes_col

logger = logging.getLogger(__name__)

# IMAP fetches are dominated by round trips, so batches are as large as memory allows:
# capped by message count and by total bytes, whichever comes first.
FETCH_BATCH = 100
FETCH_BATCH_BYTES = 20 * 1024 * 1024
FLAG_BATCH = 500
STALE_LOCK = timedelta(minutes=15)
MAX_ATTACHMENT_BYTES = 10 * 1024 * 1024
MAX_TRASH_LOOKUPS = 50
# First sync of a mailbox when the client did not choose a mode: import the newest N messages.
DEFAULT_INITIAL_LIMIT = 100


class SyncError(Exception):
    pass


def sync_mailbox(user_id: str, mailbox_id: str, initial_sync: str | None = None, limit: int | None = None) -> dict:
    mailbox = mailboxes_col().find_one({"_id": ObjectId(mailbox_id), "user_id": user_id})
    if not mailbox:
        raise LookupError("Mailbox not found")
    if not _acquire_lock(mailbox):
        return {**_empty_result(user_id, mailbox_id), "skipped_reason": "already_syncing"}

    try:
        with imap.open_mailbox(mailbox) as client:
            result = _MailboxSync(client, mailbox, user_id, mailbox_id).run(initial_sync, limit)
    except Exception as exc:
        message = str(exc) if isinstance(exc, (imap.MailboxConnectionError, SyncError)) else f"Sync failed: {exc}"
        if not isinstance(exc, imap.MailboxConnectionError):
            logger.exception("Sync of mailbox %s failed", mailbox_id)
        _release_lock(mailbox["_id"], "error", {"last_sync_error": message})
        raise SyncError(message) from exc

    cancelled = result.pop("cancelled")
    _release_lock(mailbox["_id"], "cancelled" if cancelled else "synced", {
        "last_sync_at": datetime.now(timezone.utc),
        "last_sync_error": None,
    })
    if cancelled:
        result["skipped_reason"] = "cancelled"
    return result


def stop_sync(user_id: str, mailbox_id: str) -> bool:
    result = mailboxes_col().update_one(
        {"_id": ObjectId(mailbox_id), "user_id": user_id, "sync_status": "syncing"},
        {"$set": {"sync_status": "cancelled", "sync_started_at": None}},
    )
    return result.modified_count > 0


# ── Locking ──────────────────────────────────────────────────────────────────

def _acquire_lock(mailbox: dict) -> bool:
    now = datetime.now(timezone.utc)
    return mailboxes_col().find_one_and_update(
        {
            "_id": mailbox["_id"],
            "$or": [
                {"sync_status": {"$ne": "syncing"}},
                {"sync_started_at": None},
                {"sync_started_at": {"$lte": now - STALE_LOCK}},
            ],
        },
        {"$set": {"sync_status": "syncing", "sync_started_at": now, "sync_total_fetched": 0, "sync_processed": 0}},
    ) is not None


def _release_lock(mailbox_oid, status: str, extra: dict) -> None:
    mailboxes_col().update_one(
        {"_id": mailbox_oid},
        {"$set": {"sync_status": status, "sync_started_at": None, **extra}},
    )


def _wait_for(pending: Future | None) -> None:
    if pending is not None:
        pending.result()


def _empty_result(user_id: str, mailbox_id: str) -> dict:
    total = email_metadata_col().count_documents({"user_id": user_id, "mailbox_id": mailbox_id})
    return {"synced": 0, "thread_replies_added": 0, "flags_updated": 0, "skipped": 0, "total": total, "total_fetched": 0}


# ── Sync run ─────────────────────────────────────────────────────────────────

class _MailboxSync:
    def __init__(self, client, mailbox: dict, user_id: str, mailbox_id: str):
        self.client = client
        self.mailbox = mailbox
        self.user_id = user_id
        self.mailbox_id = mailbox_id
        self.owner_email = (mailbox.get("email") or mailbox.get("username") or "").lower()
        self.emails = email_metadata_col()
        self.result = {"synced": 0, "thread_replies_added": 0, "flags_updated": 0, "skipped": 0}

    def run(self, initial_sync: str | None, limit: int | None) -> dict:
        folder = self.client.select_folder("INBOX", readonly=True)
        inbox_uids = sorted(int(uid) for uid in self.client.search(["ALL"]))
        self._handle_uidvalidity(folder.get(b"UIDVALIDITY"), inbox_uids)

        floor = self._choose_floor(initial_sync, limit, inbox_uids, folder.get(b"UIDNEXT"))
        known = self._known_uids()
        new_uids = [uid for uid in inbox_uids if uid >= floor and uid not in known]
        mailboxes_col().update_one({"_id": self.mailbox["_id"]}, {"$set": {"sync_total_fetched": len(new_uids)}})

        cancelled = self._download(new_uids)
        if not cancelled:
            known = self._known_uids()
            self.result["flags_updated"] += self._refresh_flags([uid for uid in inbox_uids if uid in known])
            self.result["flags_updated"] += self._detect_removed(set(inbox_uids), known)

        total = self.emails.count_documents({"user_id": self.user_id, "mailbox_id": self.mailbox_id})
        return {**self.result, "total": total, "total_fetched": len(new_uids), "cancelled": cancelled}

    # Floor / UID bookkeeping

    def _choose_floor(self, initial_sync: str | None, limit: int | None, inbox_uids: list[int], uid_next) -> int:
        next_uid = int(uid_next) if uid_next else (inbox_uids[-1] + 1 if inbox_uids else 1)
        if initial_sync == "all":
            floor = 0
        elif initial_sync == "only_new":
            floor = next_uid
        elif initial_sync == "last_n" and limit:
            floor = self._newest_n_floor(inbox_uids, limit)
        else:
            floor = self._current_floor(next_uid, inbox_uids)
        mailboxes_col().update_one({"_id": self.mailbox["_id"]}, {"$set": {"sync_floor_uid": floor}})
        return floor

    @staticmethod
    def _newest_n_floor(inbox_uids: list[int], limit: int) -> int:
        return inbox_uids[-limit] if len(inbox_uids) >= limit else 0

    def _current_floor(self, next_uid: int, inbox_uids: list[int]) -> int:
        if self.mailbox.get("sync_floor_uid") is not None:
            return int(self.mailbox["sync_floor_uid"])
        if not self.mailbox.get("last_sync_at"):
            return self._newest_n_floor(inbox_uids, DEFAULT_INITIAL_LIMIT)
        # Mailboxes synced by the previous implementation: derive the floor from what is stored.
        if self.mailbox.get("sync_uid_scope") != "new_since_uid":
            return 0
        lowest = self.emails.find_one(
            {"user_id": self.user_id, "mailbox_id": self.mailbox_id, "imap_uid": {"$ne": None}},
            {"imap_uid": 1}, sort=[("imap_uid", 1)],
        )
        if lowest:
            return int(lowest["imap_uid"])
        return int(self.mailbox.get("imap_last_seen_max_uid") or next_uid - 1) + 1

    def _handle_uidvalidity(self, uidvalidity, inbox_uids: list[int]) -> None:
        if uidvalidity is None:
            return
        stored = self.mailbox.get("imap_uidvalidity")
        updates: dict = {"imap_uidvalidity": int(uidvalidity)}
        if stored is not None and int(stored) != int(uidvalidity):
            # The server renumbered INBOX: forget old UIDs; messages are re-linked by Message-ID.
            scope = {"user_id": self.user_id, "mailbox_id": self.mailbox_id}
            known_count = self.emails.count_documents({**scope, "imap_uid": {"$ne": None}})
            self.emails.update_many(scope, {"$set": {"imap_uid": None, "thread_uids": []}})
            deleted_messages_col().update_many(scope, {"$set": {"imap_uid": None}})
            if self.mailbox.get("sync_floor_uid"):
                updates["sync_floor_uid"] = inbox_uids[-known_count] if 0 < known_count <= len(inbox_uids) else 0
                self.mailbox["sync_floor_uid"] = updates["sync_floor_uid"]
        mailboxes_col().update_one({"_id": self.mailbox["_id"]}, {"$set": updates})

    def _known_uids(self) -> set[int]:
        scope = {"user_id": self.user_id, "mailbox_id": self.mailbox_id}
        known: set[int] = set()
        for doc in self.emails.find({**scope, "$or": [{"imap_uid": {"$ne": None}}, {"thread_uids.0": {"$exists": True}}]},
                                    {"imap_uid": 1, "thread_uids": 1}):
            if doc.get("imap_uid") is not None:
                known.add(int(doc["imap_uid"]))
            known.update(int(uid) for uid in doc.get("thread_uids") or [])
        for doc in deleted_messages_col().find({**scope, "imap_uid": {"$ne": None}}, {"imap_uid": 1}):
            known.add(int(doc["imap_uid"]))
        return known

    # Downloading new messages

    def _message_sizes(self, uids: list[int]) -> dict[int, int]:
        """RFC822.SIZE for each UID — one cheap command that lets us size the fetch batches."""
        sizes: dict[int, int] = {}
        for start in range(0, len(uids), FLAG_BATCH):
            chunk = uids[start:start + FLAG_BATCH]
            try:
                for uid, data in self.client.fetch(chunk, ["RFC822.SIZE"]).items():
                    sizes[int(uid)] = int(data.get(b"RFC822.SIZE") or 0)
            except Exception as exc:
                logger.info("Could not read message sizes: %s", exc)
        return sizes

    def _batches(self, uids: list[int]) -> list[list[int]]:
        sizes = self._message_sizes(uids)
        batches: list[list[int]] = []
        current: list[int] = []
        current_bytes = 0
        for uid in uids:
            size = sizes.get(uid, 0)
            if current and (len(current) >= FETCH_BATCH or current_bytes + size > FETCH_BATCH_BYTES):
                batches.append(current)
                current, current_bytes = [], 0
            current.append(uid)
            current_bytes += size
        if current:
            batches.append(current)
        return batches

    def _download(self, uids: list[int]) -> bool:
        """Store new messages. Returns True if the user cancelled the sync.

        Enrichment (AI labels, priority, embeddings) runs on a worker thread so it
        overlaps the next IMAP fetch instead of adding to it.
        """
        processed = 0
        pending: Future | None = None
        with ThreadPoolExecutor(max_workers=1, thread_name_prefix="sync-enrich") as enricher:
            for batch in self._batches(uids):
                if self._cancelled():
                    _wait_for(pending)
                    return True
                new_docs, calendar_texts, html_rows = self._fetch_and_store(batch)
                bodies.save_many(html_rows)
                # Keep at most one enrichment in flight so failures surface in order.
                _wait_for(pending)
                pending = enricher.submit(self._enrich, new_docs, calendar_texts)
                processed += len(batch)
                mailboxes_col().update_one(
                    {"_id": self.mailbox["_id"]},
                    {"$set": {"sync_processed": processed, "sync_started_at": datetime.now(timezone.utc)}},
                )
            _wait_for(pending)
        return False

    def _fetch_and_store(self, batch: list[int]) -> tuple[list[dict], dict[str, str], list[dict]]:
        try:
            fetched = self.client.fetch(batch, ["BODY.PEEK[]", "FLAGS"])
        except Exception as exc:
            logger.warning("IMAP fetch of %d messages failed: %s", len(batch), exc)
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
                doc, parsed = self._store(uid, data[b"BODY[]"], data.get(b"FLAGS") or ())
            except Exception as exc:
                logger.warning("Skipping UID %s: %s", uid, exc)
                self.result["skipped"] += 1
                continue
            if doc:
                new_docs.append(doc)
                calendar_texts[doc["_id"]] = parsed["calendar_text"]
                html_rows.append({
                    "email_id": doc["_id"], "user_id": self.user_id, "mailbox_id": self.mailbox_id,
                    "message_id": doc["message_id"], "html": parsed["body_html"],
                })
        return new_docs, calendar_texts, html_rows

    def _enrich(self, new_docs: list[dict], calendar_texts: dict[str, str]) -> None:
        try:
            enrich_new_emails(self.user_id, new_docs, calendar_texts)
        except Exception as exc:
            logger.warning("Enrichment failed: %s", exc)

    def _store(self, uid: int, raw: bytes, flags) -> tuple[dict | None, dict]:
        """Store one message. Returns (new email doc or None, the parsed message)."""
        parsed = parse_message(raw, fallback_id=f"<uid-{uid}@{self.mailbox_id}>")
        message_id = parsed["message_id"]
        scope = {"user_id": self.user_id, "mailbox_id": self.mailbox_id}

        if deleted_messages_col().find_one({**scope, "message_id": message_id}):
            deleted_messages_col().update_one({**scope, "message_id": message_id}, {"$set": {"imap_uid": uid}})
            return None, parsed

        existing = self.emails.find_one(
            {**scope, "message_id": {"$in": threads.message_id_variants(message_id)}}, {"state": 1},
        )
        if existing:
            # Known message that came back to INBOX (restored on the server or UIDs renumbered).
            restored = {"imap_uid": uid}
            if existing.get("state") != SENT:
                restored["state"] = INBOX
            self.emails.update_one({"_id": existing["_id"]}, {"$set": restored})
            return None, parsed

        parent = threads.find_parent(self.user_id, self.mailbox_id, parsed)
        if parent:
            if threads.attach_reply(parent, parsed, uid, self.owner_email):
                self.result["thread_replies_added"] += 1
            return None, parsed

        doc = self._new_email_doc(uid, parsed, flags)
        try:
            self.emails.insert_one(doc)
        except DuplicateKeyError:
            return None, parsed
        self._store_attachments(doc["_id"], parsed["attachments"])
        self.result["synced"] += 1
        return doc, parsed

    def _new_email_doc(self, uid: int, parsed: dict, flags) -> dict:
        date = parsed["date"] or datetime.now(timezone.utc)
        attachments = parsed["attachments"]
        replied = imap.ANSWERED in flags
        return {
            "_id": str(uuid.uuid4()),
            "user_id": self.user_id,
            "mailbox_id": self.mailbox_id,
            "imap_uid": uid,
            "message_id": parsed["message_id"],
            "in_reply_to": parsed["in_reply_to"],
            "references": parsed["references"],
            "thread_id": (parsed["references"] or [parsed["message_id"]])[0],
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
            "attachments": [
                {"filename": a["filename"], "content_type": a["content_type"], "size": a["size"], "has_text": bool(a["text"])}
                for a in attachments
            ],
            "attachment_text": "\n\n---\n\n".join(f"[{a['filename']}]\n{a['text']}" for a in attachments if a["text"])[:32000],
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

    def _store_attachments(self, email_id: str, attachments: list[dict]) -> None:
        for index, attachment in enumerate(attachments):
            if attachment["size"] > MAX_ATTACHMENT_BYTES:
                continue
            try:
                self._save_attachment(email_id, index, attachment)
            except Exception as exc:
                # The email itself is stored; only this download becomes unavailable.
                logger.warning("Could not store attachment %s of email %s: %s", index, email_id, exc)

    def _save_attachment(self, email_id: str, index: int, attachment: dict) -> None:
        email_attachments_col().update_one(
            {"email_id": email_id, "index": index},
            {"$set": {
                "email_id": email_id,
                "user_id": self.user_id,
                "mailbox_id": self.mailbox_id,
                "index": index,
                "filename": attachment["filename"],
                "content_type": attachment["content_type"],
                "size": attachment["size"],
                "data_b64": attachment["data_b64"],
            }},
            upsert=True,
        )

    # Flags of messages we already have

    def _refresh_flags(self, uids: list[int]) -> int:
        flags_by_uid: dict[int, tuple] = {}
        for start in range(0, len(uids), FLAG_BATCH):
            try:
                for uid, data in self.client.fetch(uids[start:start + FLAG_BATCH], ["FLAGS"]).items():
                    flags_by_uid[int(uid)] = data.get(b"FLAGS") or ()
            except Exception as exc:
                logger.warning("IMAP FLAGS fetch failed: %s", exc)
        if not flags_by_uid:
            return 0

        now = datetime.now(timezone.utc)
        updated = 0
        cursor = self.emails.find(
            {"user_id": self.user_id, "mailbox_id": self.mailbox_id, "imap_uid": {"$in": list(flags_by_uid)}},
            {"imap_uid": 1, "thread_uids": 1, "read": 1, "starred": 1, "replied_at": 1, "date": 1,
             "reply_count": 1, "flags_pending_until": 1},
        )
        for doc in cursor:
            pending_until = doc.get("flags_pending_until")
            if pending_until and pending_until > now:
                continue  # a local change is still being pushed to the server
            message_flags = [flags_by_uid[u] for u in [doc["imap_uid"], *(doc.get("thread_uids") or [])] if u in flags_by_uid]
            changes: dict = {}
            is_read = all(imap.SEEN in flags for flags in message_flags)
            is_starred = any(imap.FLAGGED in flags for flags in message_flags)
            if doc.get("read") != is_read:
                changes["read"] = is_read
            if doc.get("starred") != is_starred:
                changes["starred"] = is_starred
            if imap.ANSWERED in flags_by_uid[doc["imap_uid"]] and not doc.get("replied_at"):
                changes["replied_at"] = (doc.get("date") or now).isoformat()
                changes["reply_count"] = max(1, int(doc.get("reply_count") or 0))
            if changes:
                self.emails.update_one({"_id": doc["_id"]}, {"$set": changes})
                updated += 1
        return updated

    # Messages that left INBOX on the server

    def _detect_removed(self, inbox_uids: set[int], known: set[int]) -> int:
        removed = known - inbox_uids
        if not removed:
            return 0
        scope = {"user_id": self.user_id, "mailbox_id": self.mailbox_id}
        removed_list = list(removed)
        self.emails.update_many({**scope, "thread_uids": {"$in": removed_list}},
                                {"$pull": {"thread_uids": {"$in": removed_list}}})
        deleted_messages_col().update_many({**scope, "imap_uid": {"$in": removed_list}}, {"$set": {"imap_uid": None}})

        docs = list(self.emails.find({**scope, "imap_uid": {"$in": removed_list}},
                                     {"message_id": 1, "state": 1}))
        visible = [d for d in docs if d.get("state") == INBOX]
        visible_ids = {d["_id"] for d in visible}
        in_trash = self._message_ids_in_trash([d["message_id"] for d in visible[:MAX_TRASH_LOOKUPS]])
        for doc in docs:
            changes: dict = {"imap_uid": None}
            if doc["_id"] in visible_ids:
                changes["state"] = TRASHED if doc["message_id"] in in_trash else ARCHIVED
                changes["previous_state"] = INBOX
            self.emails.update_one({"_id": doc["_id"]}, {"$set": changes})
        return len(visible)

    def _message_ids_in_trash(self, message_ids: list[str]) -> set[str]:
        if not message_ids:
            return set()
        found: set[str] = set()
        try:
            trash = imap.resolve_folder(self.client, "trash")
            if trash:
                self.client.select_folder(trash, readonly=True)
                found = {mid for mid in message_ids if imap.find_uids(self.client, [mid])}
        except Exception as exc:
            logger.info("Trash lookup failed: %s", exc)
        finally:
            self.client.select_folder("INBOX", readonly=True)
        return found

    def _cancelled(self) -> bool:
        doc = mailboxes_col().find_one({"_id": self.mailbox["_id"]}, {"sync_status": 1})
        return not doc or doc.get("sync_status") == "cancelled"
