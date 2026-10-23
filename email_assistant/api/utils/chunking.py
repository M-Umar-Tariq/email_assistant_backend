"""Split text into overlapping token chunks for embedding."""

from functools import lru_cache

import tiktoken
from django.conf import settings


@lru_cache(maxsize=1)
def _encoding():
    try:
        return tiktoken.encoding_for_model(settings.OPENAI_EMBEDDING_MODEL)
    except KeyError:
        return tiktoken.get_encoding("cl100k_base")


def chunk_text(text: str) -> list[str]:
    encoding = _encoding()
    tokens = encoding.encode(text)
    size = settings.CHUNK_SIZE_TOKENS
    step = max(1, size - settings.CHUNK_OVERLAP_TOKENS)
    chunks = [encoding.decode(tokens[start:start + size]) for start in range(0, len(tokens), step)]
    return chunks or [text]
