"""OpenAI embedding helpers."""

from django.conf import settings

from api.utils.llm import openai_client

_MAX_INPUTS_PER_CALL = 100


def embed_texts(texts: list[str]) -> list[list[float]]:
    vectors: list[list[float]] = []
    for start in range(0, len(texts), _MAX_INPUTS_PER_CALL):
        batch = [text or " " for text in texts[start:start + _MAX_INPUTS_PER_CALL]]
        response = openai_client().embeddings.create(input=batch, model=settings.OPENAI_EMBEDDING_MODEL)
        vectors.extend(item.embedding for item in response.data)
    return vectors


def embed_text(text: str) -> list[float]:
    return embed_texts([text])[0]
