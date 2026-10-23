"""Qdrant access for semantic search. Qdrant holds only embedded text chunks;
the authoritative email content lives in MongoDB."""

import logging
import uuid

from django.conf import settings
from qdrant_client.models import FieldCondition, Filter, MatchAny, MatchValue, PointStruct

from api.utils.chunking import chunk_text
from api.utils.embedding import embed_text, embed_texts
from database.db import get_qdrant

logger = logging.getLogger(__name__)


def _collection() -> str:
    return settings.QDRANT_COLLECTION_EMAIL_CHUNKS


def _filter(user_id: str, **fields) -> Filter:
    conditions = [FieldCondition(key="user_id", match=MatchValue(value=user_id))]
    for key, value in fields.items():
        if value is None:
            continue
        match = MatchAny(any=list(value)) if isinstance(value, (list, tuple, set)) else MatchValue(value=value)
        conditions.append(FieldCondition(key=key, match=match))
    return Filter(must=conditions)


def _chunks_for(email: dict) -> list[str]:
    text = "\n\n".join(filter(None, [email.get("body_text"), email.get("attachment_text")]))
    return chunk_text(text) if text.strip() else [email.get("subject") or "(empty)"]


def index_emails(emails: list[dict]) -> None:
    """Embed subject + body + attachment text of each email and store the chunks."""
    pending = [(email, index, chunk) for email in emails for index, chunk in enumerate(_chunks_for(email))]
    if not pending:
        return
    vectors = embed_texts([f"{email.get('subject', '')}\n\n{chunk}" for email, _, chunk in pending])
    points = [
        PointStruct(
            id=str(uuid.uuid4()),
            vector=vector,
            payload={
                "email_id": email["_id"],
                "user_id": email["user_id"],
                "mailbox_id": email["mailbox_id"],
                "chunk_index": index,
                "body_chunk": chunk,
                "subject": email.get("subject", ""),
                "from_name": email.get("from_name", ""),
                "from_email": email.get("from_email", ""),
            },
        )
        for (email, index, chunk), vector in zip(pending, vectors)
    ]
    get_qdrant().upsert(collection_name=_collection(), points=points)


def search_chunks(user_id: str, query: str, mailbox_id: str | None = None, limit: int = 100) -> list[dict]:
    """Return matching chunk payloads (with `score`), best first."""
    response = get_qdrant().query_points(
        collection_name=_collection(),
        query=embed_text(query),
        query_filter=_filter(user_id, mailbox_id=mailbox_id),
        limit=max(1, min(limit, 500)),
        with_payload=True,
    )
    return [{**point.payload, "score": point.score} for point in response.points]


def delete_chunks(user_id: str, *, email_ids: list[str] | None = None, mailbox_id: str | None = None) -> None:
    """Delete vectors for some emails, a whole mailbox, or (no filters) every email of the user."""
    try:
        get_qdrant().delete(
            collection_name=_collection(),
            points_selector=_filter(user_id, email_id=email_ids, mailbox_id=mailbox_id),
        )
    except Exception as exc:
        logger.warning("Qdrant delete failed for user %s: %s", user_id, exc)


def legacy_email_content(user_id: str, email_id: str) -> dict:
    """Read content stored by the old design (everything in Qdrant payloads).

    Used once per email to migrate it into MongoDB. Returns {} when nothing is found.
    """
    try:
        points, _ = get_qdrant().scroll(
            collection_name=_collection(),
            scroll_filter=_filter(user_id, email_id=email_id),
            limit=500,
            with_payload=True,
            with_vectors=False,
        )
    except Exception as exc:
        logger.warning("Qdrant scroll failed for email %s: %s", email_id, exc)
        return {}
    if not points:
        return {}
    chunks = sorted((p.payload for p in points), key=lambda p: p.get("chunk_index", 0))
    first = chunks[0]
    return {
        "body_text": "\n".join(c.get("body_chunk", "") for c in chunks),
        "body_html": first.get("body_html") or "",
        "to": first.get("to"),
        "attachments": first.get("attachments"),
        "attachment_text": first.get("attachment_text") or "",
        "has_attachment": bool(first.get("has_attachment")),
    }
