"""BM25 Lexical Search and Reciprocal Rank Fusion (RRF) for Hybrid Retrieval."""

import math
import re
from collections import Counter
from database.db import email_metadata_col

# --------------------------------------------------
# Constants
# --------------------------------------------------

_TOKEN_PATTERN = re.compile(r"[A-Za-z0-9_\-\.\#\@]+", re.UNICODE)
_STOP_WORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from",
    "has", "he", "in", "is", "it", "its", "of", "on", "that", "the",
    "to", "was", "were", "will", "with", "me", "my", "you", "your",
}

# BM25 Hyperparameters
DEFAULT_K1 = 1.5
DEFAULT_B = 0.75
SUBJECT_BOOST = 2.5
SENDER_BOOST = 1.5


# --------------------------------------------------
# Tokenizer
# --------------------------------------------------

def tokenize(text: str) -> list[str]:
    """Tokenize text into lowercase alphanumeric and identifier tokens."""
    if not text:
        return []
    tokens = _TOKEN_PATTERN.findall(text.lower())
    return [t for t in tokens if len(t) > 1 and t not in _STOP_WORDS]


# --------------------------------------------------
# BM25 Scoring
# --------------------------------------------------

def compute_bm25_score(
    query_tokens: list[str],
    doc_tokens: list[str],
    avg_dl: float,
    doc_freqs: dict[str, int],
    total_docs: int,
    k1: float = DEFAULT_K1,
    b: float = DEFAULT_B,
) -> float:
    """Calculate the Okapi BM25 score for a document against query tokens."""
    if not doc_tokens or not query_tokens or total_docs == 0:
        return 0.0

    doc_len = len(doc_tokens)
    tf_counts = Counter(doc_tokens)
    score = 0.0

    for token in query_tokens:
        tf = tf_counts.get(token, 0)
        if tf == 0:
            continue

        df = doc_freqs.get(token, 1)
        # Standard Robertson-Spärck Jones IDF formula with smoothing
        idf = math.log(1.0 + (total_docs - df + 0.5) / (df + 0.5))

        # Length normalization
        norm = 1.0 - b + b * (doc_len / (avg_dl or 1.0))
        term_score = idf * ((tf * (k1 + 1.0)) / (tf + k1 * norm))
        score += term_score

    return score


# --------------------------------------------------
# Lexical BM25 Search in MongoDB
# --------------------------------------------------

def bm25_search_emails(
    user_id: str,
    query: str,
    mailbox_id: str | None = None,
    limit: int = 50,
) -> list[dict]:
    """Perform BM25 search across user emails in MongoDB.

    Returns:
        List of candidate dictionaries:
        [{
            "email_id": str,
            "subject": str,
            "from_name": str,
            "from_email": str,
            "body_chunk": str,
            "score": float,
        }]
    """
    query_tokens = tokenize(query)
    if not query_tokens:
        return []

    # Build regex filter for MongoDB candidate retrieval
    # Match any of the distinct query tokens in subject, preview, body_text, or sender
    clauses = []
    for token in query_tokens[:10]:
        escaped = re.escape(token)
        clauses.append({"subject": {"$regex": escaped, "$options": "i"}})
        clauses.append({"preview": {"$regex": escaped, "$options": "i"}})
        clauses.append({"body_text": {"$regex": escaped, "$options": "i"}})
        clauses.append({"from_name": {"$regex": escaped, "$options": "i"}})
        clauses.append({"from_email": {"$regex": escaped, "$options": "i"}})

    mongo_filter: dict = {
        "user_id": user_id,
        "$or": clauses,
    }

    if mailbox_id:
        mongo_filter["mailbox_id"] = mailbox_id

    projection = {
        "_id": 1,
        "subject": 1,
        "from_name": 1,
        "from_email": 1,
        "body_text": 1,
        "preview": 1,
    }

    # Fetch candidate email documents (up to 3x limit)
    cursor = email_metadata_col().find(mongo_filter, projection).limit(max(30, limit * 2))
    candidates = list(cursor)

    if not candidates:
        return []

    # Prepare document tokens with field-specific weights
    doc_token_lists = []
    for doc in candidates:
        subject_tokens = tokenize(doc.get("subject") or "")
        sender_tokens = tokenize(
            f"{doc.get('from_name', '')} {doc.get('from_email', '')}"
        )
        body_tokens = tokenize(doc.get("body_text") or doc.get("preview") or "")

        # Apply term frequency weighting by duplicating tokens for boosted fields
        boosted_tokens = (
            subject_tokens * int(SUBJECT_BOOST)
            + sender_tokens * int(SENDER_BOOST)
            + body_tokens
        )
        doc_token_lists.append(boosted_tokens)

    # Calculate corpus statistics
    total_docs = len(candidates)
    total_tokens = sum(len(tl) for tl in doc_token_lists)
    avg_dl = (total_tokens / total_docs) if total_docs > 0 else 1.0

    # Calculate Document Frequency (DF) for each query token
    doc_freqs: dict[str, int] = {}
    for token in query_tokens:
        df = sum(1 for tl in doc_token_lists if token in tl)
        doc_freqs[token] = df

    # Score each candidate using BM25
    scored_candidates = []
    for doc, doc_tokens in zip(candidates, doc_token_lists):
        score = compute_bm25_score(
            query_tokens=query_tokens,
            doc_tokens=doc_tokens,
            avg_dl=avg_dl,
            doc_freqs=doc_freqs,
            total_docs=total_docs,
        )

        email_id = str(doc["_id"])
        body_snippet = (doc.get("body_text") or doc.get("preview") or "")[:1500]

        scored_candidates.append({
            "email_id": email_id,
            "subject": doc.get("subject", ""),
            "from_name": doc.get("from_name", ""),
            "from_email": doc.get("from_email", ""),
            "body_chunk": body_snippet,
            "score": score,
        })

    # Sort candidates by BM25 score descending
    scored_candidates.sort(key=lambda c: c["score"], reverse=True)
    return scored_candidates[:limit]


# --------------------------------------------------
# Reciprocal Rank Fusion (RRF)
# --------------------------------------------------

def reciprocal_rank_fusion(
    dense_results: list[dict],
    sparse_results: list[dict],
    k: int = 60,
    dense_weight: float = 1.0,
    sparse_weight: float = 1.0,
    limit: int = 40,
) -> list[dict]:
    """Combine Dense (Vector) and Sparse (BM25) search results via Reciprocal Rank Fusion (RRF).

    Formula:
        RRF_score(d) = dense_weight / (k + rank_dense) + sparse_weight / (k + rank_sparse)

    Returns:
        Deduplicated, merged candidate list sorted by fused score.
    """
    fused_scores: dict[str, float] = {}
    candidate_meta: dict[str, dict] = {}

    # 1. Process Dense Vector Candidates
    for rank, item in enumerate(dense_results):
        email_id = str(item.get("email_id") or "")
        if not email_id:
            continue
        rrf_val = dense_weight / (k + rank + 1)
        fused_scores[email_id] = fused_scores.get(email_id, 0.0) + rrf_val
        if email_id not in candidate_meta:
            candidate_meta[email_id] = item

    # 2. Process Sparse BM25 Candidates
    for rank, item in enumerate(sparse_results):
        email_id = str(item.get("email_id") or "")
        if not email_id:
            continue
        rrf_val = sparse_weight / (k + rank + 1)
        fused_scores[email_id] = fused_scores.get(email_id, 0.0) + rrf_val
        if email_id not in candidate_meta:
            candidate_meta[email_id] = item

    # 3. Sort by fused score descending
    sorted_items = sorted(
        fused_scores.items(),
        key=lambda pair: pair[1],
        reverse=True,
    )

    results = []
    for email_id, fused_score in sorted_items[:limit]:
        meta = candidate_meta[email_id]
        results.append({
            **meta,
            "rrf_score": fused_score,
        })

    return results

