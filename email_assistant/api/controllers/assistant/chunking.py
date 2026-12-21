
"""Split text into overlapping token chunks for embeddings."""

from functools import lru_cache

import tiktoken
from django.conf import settings


# --------------------------------------------------
# Get Token Encoding
# --------------------------------------------------

@lru_cache(maxsize=1)
def _encoding():
    """Get the tokenizer for the configured embedding model."""

    try:
        encoding = tiktoken.encoding_for_model(
            settings.OPENAI_EMBEDDING_MODEL
        )

    except KeyError:
        encoding = tiktoken.get_encoding(
            "cl100k_base"
        )

    return encoding


# --------------------------------------------------
# Split Text into Chunks
# --------------------------------------------------

def chunk_text(text: str) -> list[str]:
    """Split text into token chunks with overlap."""

    # Get tokenizer
    encoding = _encoding()

    # Convert text into tokens
    tokens = encoding.encode(text)

    # Get chunk configuration
    size = settings.CHUNK_SIZE_TOKENS
    overlap = settings.CHUNK_OVERLAP_TOKENS

    # Calculate distance between chunk starting positions
    step = max(1, size - overlap)

    # Generate overlapping chunks
    chunks = []

    for start in range(0, len(tokens), step):

        # Select tokens for the current chunk
        chunk_tokens = tokens[start:start + size]

        # Convert tokens back into text
        chunk = encoding.decode(chunk_tokens)

        chunks.append(chunk)

    # Return original text if no chunks were generated
    return chunks or [text]
