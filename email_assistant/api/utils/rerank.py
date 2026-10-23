"""Cohere reranking helper."""

from functools import lru_cache

import cohere
from django.conf import settings


@lru_cache(maxsize=1)
def _client():
    return cohere.ClientV2(api_key=settings.COHERE_API_KEY)


def rerank(query: str, documents: list[str], top_n: int = 20) -> list[dict]:
    """Return [{"index", "relevance_score"}] ordered by relevance. Falls back to input order
    when Cohere is not configured or fails, so search still works without a reranker."""
    if not documents:
        return []
    top_n = max(1, min(top_n, len(documents)))
    if settings.COHERE_API_KEY:
        try:
            response = _client().rerank(
                model=settings.COHERE_RERANK_MODEL, query=query, documents=documents, top_n=top_n,
            )
            return [{"index": r.index, "relevance_score": r.relevance_score} for r in response.results]
        except Exception:
            pass
    return [{"index": i, "relevance_score": 0.0} for i in range(top_n)]
