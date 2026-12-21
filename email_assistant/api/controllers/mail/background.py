"""Run slow side effects (IMAP flag pushes, re-labelling) without blocking HTTP responses."""

import logging
from concurrent.futures import ThreadPoolExecutor

logger = logging.getLogger(__name__)

_executor = ThreadPoolExecutor(max_workers=8, thread_name_prefix="background")


def _run_logged(fn, args, kwargs):
    try:
        fn(*args, **kwargs)
    except Exception:
        logger.exception("Background task %s failed", getattr(fn, "__name__", fn))


def run_in_background(fn, *args, **kwargs) -> None:
    _executor.submit(_run_logged, fn, args, kwargs)
