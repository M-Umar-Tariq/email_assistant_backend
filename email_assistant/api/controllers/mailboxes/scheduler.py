"""
Background auto-sync scheduler for Smart Mail AI.

Periodically inspects user_settings for auto_sync_minutes > 0 and synchronizes
mailboxes whose last_sync_at is older than the configured interval. Runs as a
background daemon thread inside the Django server process.
"""

import logging
import os
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone

logger = logging.getLogger(__name__)

_executor = ThreadPoolExecutor(max_workers=3, thread_name_prefix="auto-sync")
_scheduler_started = False
_lock = threading.Lock()


def _run_mailbox_sync(user_id: str, mailbox_id: str, email: str, interval: int):
    try:
        from api.controllers.mailboxes import sync
        logger.info(
            "Auto-sync starting for mailbox %s (%s), interval: %dm",
            email,
            mailbox_id,
            interval,
        )
        res = sync.sync_mailbox(user_id=user_id, mailbox_id=mailbox_id)
        logger.info(
            "Auto-sync completed for mailbox %s (%s): %s",
            email,
            mailbox_id,
            res.get("skipped_reason") or "synced",
        )
    except Exception as exc:
        logger.warning(
            "Auto-sync failed for mailbox %s (%s): %s",
            email,
            mailbox_id,
            exc,
        )


def _scheduler_loop():
    logger.info("Smart Mail background auto-sync scheduler loop started")
    time.sleep(5)  # Initial grace period on server startup

    while True:
        try:
            from database.db import mailboxes_col, user_settings_col

            now = datetime.now(timezone.utc)
            settings_cursor = user_settings_col().find(
                {"auto_sync_minutes": {"$gt": 0}},
                {"user_id": 1, "auto_sync_minutes": 1, "_id": 0},
            )

            for setting in settings_cursor:
                user_id = str(setting.get("user_id", ""))
                if not user_id:
                    continue
                interval_min = int(setting.get("auto_sync_minutes", 15))
                if interval_min <= 0:
                    continue

                threshold = now - timedelta(minutes=interval_min)

                mailboxes = list(mailboxes_col().find({"user_id": user_id}))

                for mb in mailboxes:
                    mb_id = str(mb["_id"])
                    email = mb.get("email", "")
                    sync_status = mb.get("sync_status")
                    sync_started_at = mb.get("sync_started_at")
                    last_sync_at = mb.get("last_sync_at")

                    # Handle stuck syncs (stale locks older than 15 minutes)
                    if sync_status == "syncing":
                        if sync_started_at and (now - sync_started_at) > timedelta(minutes=15):
                            logger.warning(
                                "Releasing stale sync lock on mailbox %s (started %s)",
                                email,
                                sync_started_at,
                            )
                            mailboxes_col().update_one(
                                {"_id": mb["_id"]},
                                {
                                    "$set": {
                                        "sync_status": "error",
                                        "last_sync_error": "Previous sync timed out",
                                        "sync_started_at": None,
                                    }
                                },
                            )
                        continue

                    # Check if due: never synced, or last_sync_at <= threshold
                    is_due = (last_sync_at is None) or (last_sync_at <= threshold)
                    if is_due:
                        logger.info(
                            "Scheduling auto-sync for %s (last sync: %s, threshold: %s)",
                            email,
                            last_sync_at,
                            threshold,
                        )
                        _executor.submit(_run_mailbox_sync, user_id, mb_id, email, interval_min)

        except Exception as exc:
            logger.exception("Error in auto-sync scheduler loop: %s", exc)

        time.sleep(30)


def start_scheduler():
    global _scheduler_started
    with _lock:
        if _scheduler_started:
            return

        command = sys.argv[1] if len(sys.argv) > 1 else ""
        if command in ("migrate", "makemigrations", "collectstatic", "test", "check", "shell"):
            return

        if "runserver" in sys.argv and os.environ.get("RUN_MAIN") != "true":
            return

        _scheduler_started = True
        thread = threading.Thread(
            target=_scheduler_loop,
            daemon=True,
            name="smart-mail-auto-sync-scheduler",
        )
        thread.start()
        logger.info("Smart Mail auto-sync scheduler background thread launched")

