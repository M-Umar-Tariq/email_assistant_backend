
"""Generate text embeddings using OpenAI."""

from django.conf import settings

from api.controllers.assistant.llm import openai_client


# --------------------------------------------------
# Constants
# --------------------------------------------------

_MAX_INPUTS_PER_CALL = 100


# --------------------------------------------------
# Generate Embeddings for Multiple Texts
# --------------------------------------------------

def embed_texts(texts: list[str]) -> list[list[float]]:
    """Generate embeddings for multiple texts in batches of 100."""

    vectors: list[list[float]] = []

    # Process texts in batches
    for start in range(0, len(texts), _MAX_INPUTS_PER_CALL):

        # Get the current batch
        batch = texts[
            start:start + _MAX_INPUTS_PER_CALL
        ]

        # Replace empty text with a single space
        batch = [
            text or " "
            for text in batch
        ]

        # Request embeddings from OpenAI
        response = openai_client().embeddings.create(
            input=batch,
            model=settings.OPENAI_EMBEDDING_MODEL,
        )

        # Collect generated embeddings
        for item in response.data:
            vectors.append(item.embedding)

    return vectors


# --------------------------------------------------
# Generate Embedding for a Single Text
# --------------------------------------------------

def embed_text(text: str) -> list[float]:
    """Generate an embedding for a single text."""

    # Reuse the batch embedding function
    vectors = embed_texts([text])

    # Return the first embedding
    return vectors[0]
