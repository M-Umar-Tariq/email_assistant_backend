import logging
import uuid

from django.conf import settings

from qdrant_client.models import (
    FieldCondition,
    Filter,
    MatchAny,
    MatchValue,
    PointStruct,
)

from api.controllers.mail.serialization import (
    LIST_PROJECTION,
    serialize_email,
)

from api.controllers.assistant.bm25 import (
    bm25_search_emails,
    reciprocal_rank_fusion,
)
from api.controllers.assistant.chunking import chunk_text
from api.controllers.assistant.embedding import embed_text, embed_texts
from api.controllers.assistant.rerank import rerank

from database.db import email_metadata_col, get_qdrant


# --------------------------------------------------
# Configuration
# --------------------------------------------------

logger = logging.getLogger(__name__)

CANDIDATE_FACTOR = 3
RERANK_FACTOR = 2
MAX_CANDIDATES = 100


# --------------------------------------------------
# Get Qdrant Collection Name
# --------------------------------------------------

def _collection() -> str:
    return settings.QDRANT_COLLECTION_EMAIL_CHUNKS


# --------------------------------------------------
# Build Qdrant Filter
# --------------------------------------------------

def _filter(user_id: str, **fields) -> Filter:
    """Filter vectors by user and optional fields."""

    # Always restrict search to the user
    conditions = [
        FieldCondition(
            key="user_id",
            match=MatchValue(value=user_id),
        )
    ]

    # Add optional filters
    for key, value in fields.items():

        if value is None:
            continue

        # Match multiple values
        if isinstance(value, (list, tuple, set)):
            match = MatchAny(any=list(value))

        # Match a single value
        else:
            match = MatchValue(value=value)

        conditions.append(
            FieldCondition(
                key=key,
                match=match,
            )
        )

    return Filter(must=conditions)


# --------------------------------------------------
# Prepare Email Text Chunks
# --------------------------------------------------

def _chunks_for(email: dict) -> list[str]:
    """Split email body and attachment text into chunks."""

    # Combine body and attachment content
    text = "\n\n".join(
        filter(
            None,
            [
                email.get("body_text"),
                email.get("attachment_text"),
            ],
        )
    )

    # Chunk available text
    if text.strip():
        return chunk_text(text)

    # Use subject when no body text exists
    return [
        email.get("subject") or "(empty)"
    ]


# ==================================================
# INDEX EMAILS
# ==================================================

def index_emails(emails: list[dict]) -> None:
    """Generate embeddings and store email chunks in Qdrant."""

    # Step 1: Prepare all email chunks
    pending = []

    for email in emails:

        chunks = _chunks_for(email)

        for index, chunk in enumerate(chunks):
            pending.append(
                (email, index, chunk)
            )

    if not pending:
        return

    # Step 2: Prepare text for embedding
    texts = []

    for email, index, chunk in pending:

        text = (
            f"{email.get('subject', '')}\n\n{chunk}"
        )

        texts.append(text)

    # Step 3: Generate embeddings
    vectors = embed_texts(texts)

    # Step 4: Create Qdrant points
    points = []

    for (email, index, chunk), vector in zip(
        pending,
        vectors,
    ):

        point = PointStruct(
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

        points.append(point)

    # Step 5: Store vectors in Qdrant
    get_qdrant().upsert(
        collection_name=_collection(),
        points=points,
    )


# ==================================================
# SEARCH VECTOR CHUNKS
# ==================================================

def search_chunks(
    user_id: str,
    query: str,
    mailbox_id: str | None = None,
    limit: int = 100,
) -> list[dict]:
    """Search Qdrant and return relevant chunks with scores."""

    # Step 1: Generate query embedding
    query_vector = embed_text(query)

    # Step 2: Build user and mailbox filters
    search_filter = _filter(
        user_id,
        mailbox_id=mailbox_id,
    )

    # Step 3: Limit number of results
    search_limit = max(
        1,
        min(limit, 500),
    )

    # Step 4: Search Qdrant
    response = get_qdrant().query_points(
        collection_name=_collection(),
        query=query_vector,
        query_filter=search_filter,
        limit=search_limit,
        with_payload=True,
    )

    # Step 5: Format matching chunks
    results = []

    for point in response.points:

        chunk = {
            **point.payload,
            "score": point.score,
        }

        results.append(chunk)

    return results


# ==================================================
# RANK EMAILS BY RELEVANCE
# ==================================================

def ranked_email_ids(
    user_id: str,
    query: str,
    mailbox_id: str | None = None,
    limit: int = 20,
    candidates: int | None = None,
) -> list[tuple[str, float]]:
    """Return unique email IDs ordered by hybrid relevance (Dense Vectors + BM25 + Cohere Rerank)."""

    # Step 1: Calculate candidate count
    candidates = candidates or min(
        MAX_CANDIDATES,
        max(40, limit * CANDIDATE_FACTOR),
    )

    # Step 2a: Retrieve Dense Vector Chunks (Semantic search)
    dense_chunks = []
    try:
        dense_chunks = search_chunks(
            user_id,
            query,
            mailbox_id,
            limit=candidates,
        )
    except Exception as exc:
        logger.warning("Dense vector search unavailable: %s", exc)

    # Step 2b: Retrieve Sparse BM25 Candidates (Lexical keyword & exact token search)
    sparse_candidates = []
    try:
        sparse_candidates = bm25_search_emails(
            user_id,
            query,
            mailbox_id,
            limit=candidates,
        )
    except Exception as exc:
        logger.warning("Sparse BM25 search unavailable: %s", exc)

    # Step 2c: Fuse Dense and Sparse candidates using Reciprocal Rank Fusion (RRF)
    if dense_chunks and sparse_candidates:
        candidates_list = reciprocal_rank_fusion(
            dense_results=dense_chunks,
            sparse_results=sparse_candidates,
            limit=candidates,
        )
    elif dense_chunks:
        candidates_list = dense_chunks
    elif sparse_candidates:
        candidates_list = sparse_candidates
    else:
        return []

    # Step 3: Prepare documents for cross-encoder reranking
    documents = []

    for chunk in candidates_list:
        text = (
            f"Subject: {chunk.get('subject', '')}\n"
            f"From: {chunk.get('from_name', '')} "
            f"<{chunk.get('from_email', '')}>\n\n"
            f"{chunk.get('body_chunk', '')}"
        )
        documents.append(text)

    # Step 4: Calculate reranking limit
    rerank_limit = min(
        len(documents),
        max(20, limit * RERANK_FACTOR),
    )

    # Step 5: Cross-Encoder Rerank
    reranked = rerank(
        query,
        documents,
        top_n=rerank_limit,
    )

    # Step 6: Deduplicate by email_id and build ranked list
    ranked: list[tuple[str, float]] = []
    seen: set[str] = set()

    for item in reranked:
        email_id = candidates_list[item["index"]].get("email_id")

        if email_id and email_id not in seen:
            seen.add(email_id)
            ranked.append((
                email_id,
                item["relevance_score"],
            ))

        if len(ranked) >= limit:
            break

    return ranked


# ==================================================
# SEARCH EMAILS
# ==================================================

def search_emails(
    user_id: str,
    query: str,
    mailbox_id: str | None = None,
    limit: int = 20,
) -> list[dict]:
    """Search emails and return serialized MongoDB documents."""

    # Step 1: Get ranked email IDs
    ranked = ranked_email_ids(
        user_id,
        query,
        mailbox_id,
        limit,
    )

    # Step 2: Extract email IDs
    email_ids = [
        email_id
        for email_id, score in ranked
    ]

    # Step 3: Find matching emails in MongoDB
    query_filter = {
        "_id": {
            "$in": email_ids
        },
        "user_id": user_id,
    }

    email_docs = email_metadata_col().find(
        query_filter,
        dict(LIST_PROJECTION),
    )

    # Step 4: Create lookup by email ID
    docs = {}

    for doc in email_docs:
        docs[doc["_id"]] = doc

    # Step 5: Return existing emails in relevance order
    results = []

    for email_id, score in ranked:

        # Ignore vectors belonging to deleted emails
        if email_id not in docs:
            continue

        email = serialize_email(
            docs[email_id]
        )

        results.append({
            **email,
            "relevance_score": score,
        })

    return results


# ==================================================
# DELETE EMAIL VECTORS
# ==================================================

def delete_chunks(
    user_id: str,
    *,
    email_ids: list[str] | None = None,
    mailbox_id: str | None = None,
) -> None:
    """Delete vectors by email, mailbox, or user."""

    try:
        # Build deletion filter
        delete_filter = _filter(
            user_id,
            email_id=email_ids,
            mailbox_id=mailbox_id,
        )

        # Delete matching vectors
        get_qdrant().delete(
            collection_name=_collection(),
            points_selector=delete_filter,
        )

    except Exception as exc:
        logger.warning(
            "Qdrant delete failed for user %s: %s",
            user_id,
            exc,
        )


# ==================================================
# LEGACY EMAIL CONTENT
# ==================================================

def legacy_email_content(
    user_id: str,
    email_id: str,
) -> dict:
    """Retrieve old email content stored in Qdrant payloads."""

    # Step 1: Retrieve legacy vector points
    try:
        points, _ = get_qdrant().scroll(
            collection_name=_collection(),
            scroll_filter=_filter(
                user_id,
                email_id=email_id,
            ),
            limit=500,
            with_payload=True,
            with_vectors=False,
        )

    except Exception as exc:
        logger.warning(
            "Qdrant scroll failed for email %s: %s",
            email_id,
            exc,
        )
        return {}

    # Step 2: Handle missing vectors
    if not points:
        return {}

    # Step 3: Sort chunks by their original order
    chunks = sorted(
        (point.payload for point in points),
        key=lambda payload: payload.get("chunk_index", 0),
    )

    # Step 4: Get metadata from the first chunk
    first = chunks[0]

    # Step 5: Combine stored email body chunks
    body_text = "\n".join(
        chunk.get("body_chunk", "")
        for chunk in chunks
    )

    # Step 6: Return legacy email information
    return {
        "body_text": body_text,
        "body_html": first.get("body_html") or "",
        "to": first.get("to"),
        "attachments": first.get("attachments"),
        "attachment_text": first.get("attachment_text") or "",
        "has_attachment": bool(
            first.get("has_attachment")
        ),
    }
