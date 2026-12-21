
"""Rerank search results using Cohere."""

from functools import lru_cache

import cohere
from django.conf import settings


# --------------------------------------------------
# Initialize Cohere Client
# --------------------------------------------------

@lru_cache(maxsize=1)
def _client():
    """Create and cache the Cohere client."""

    client = cohere.ClientV2(
        api_key=settings.COHERE_API_KEY
    )

    return client


# --------------------------------------------------
# Rerank Documents
# --------------------------------------------------

def rerank(
    query: str,
    documents: list[str],
    top_n: int = 20,
) -> list[dict]:
    """Rank documents by relevance to the query.

    If Cohere is unavailable, preserve the original document order.
    """

    # Return empty results when no documents exist
    if not documents:
        return []

    # Limit results to the number of available documents
    top_n = max(
        1,
        min(top_n, len(documents)),
    )

    # Try Cohere reranking if an API key exists
    if settings.COHERE_API_KEY:

        try:
            # Request relevance scores from Cohere
            response = _client().rerank(
                model=settings.COHERE_RERANK_MODEL,
                query=query,
                documents=documents,
                top_n=top_n,
            )

            # Format reranked results
            results = []

            for item in response.results:
                results.append({
                    "index": item.index,
                    "relevance_score": item.relevance_score,
                })

            return results

        except Exception:
            # Fall back to original order if Cohere fails
            pass

    # Return original document order without reranking
    results = []

    for index in range(top_n):
        results.append({
            "index": index,
            "relevance_score": 0.0,
        })

    return results
