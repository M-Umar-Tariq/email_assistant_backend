"""Semantic email search: embed the query, find similar chunks in Qdrant, rerank with Cohere."""

from api.emails.serialization import serialize_email
from api.utils.rerank import rerank
from api.utils.vector_store import search_chunks
from database.db import email_metadata_col

_LIST_PROJECTION = {"body_text": 0, "attachment_text": 0, "thread_replies": 0, "sent_replies": 0}


# Oversampling factors: how many chunks to pull from Qdrant, and how many of those to
# send to the reranker, relative to the number of emails asked for. Both cost latency.
CANDIDATE_FACTOR = 3
RERANK_FACTOR = 2
MAX_CANDIDATES = 100


def ranked_email_ids(user_id: str, query: str, mailbox_id: str | None = None, limit: int = 20,
                     candidates: int | None = None) -> list[tuple[str, float]]:
    """Return [(email_id, relevance)] best first, one entry per email."""
    candidates = candidates or min(MAX_CANDIDATES, max(40, limit * CANDIDATE_FACTOR))
    chunks = search_chunks(user_id, query, mailbox_id, limit=candidates)
    if not chunks:
        return []
    documents = [
        f"Subject: {c.get('subject', '')}\nFrom: {c.get('from_name', '')} <{c.get('from_email', '')}>\n\n{c.get('body_chunk', '')}"
        for c in chunks
    ]
    ranked: list[tuple[str, float]] = []
    seen: set[str] = set()
    for item in rerank(query, documents, top_n=min(len(documents), max(20, limit * RERANK_FACTOR))):
        email_id = chunks[item["index"]].get("email_id")
        if email_id and email_id not in seen:
            seen.add(email_id)
            ranked.append((email_id, item["relevance_score"]))
        if len(ranked) >= limit:
            break
    return ranked


def search_emails(user_id: str, query: str, mailbox_id: str | None = None, limit: int = 20) -> list[dict]:
    ranked = ranked_email_ids(user_id, query, mailbox_id, limit)
    docs = {
        doc["_id"]: doc
        for doc in email_metadata_col().find({"_id": {"$in": [eid for eid, _ in ranked]}, "user_id": user_id}, dict(_LIST_PROJECTION))
    }
    # Vectors of deleted emails can outlive them briefly; only return emails that still exist.
    return [
        {**serialize_email(docs[email_id]), "relevance_score": score}
        for email_id, score in ranked
        if email_id in docs
    ]
