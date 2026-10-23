"""OpenAI chat helpers."""

import json
from functools import lru_cache

from django.conf import settings
from openai import OpenAI


@lru_cache(maxsize=1)
def openai_client() -> OpenAI:
    return OpenAI(api_key=settings.OPENAI_API_KEY)


def chat_multi(messages: list[dict], temperature: float = 0.7, max_tokens: int = 2048, model: str | None = None) -> str:
    response = openai_client().chat.completions.create(
        model=model or settings.OPENAI_CHAT_MODEL,
        messages=messages,
        temperature=temperature,
        max_tokens=max_tokens,
    )
    return response.choices[0].message.content or ""


def chat(system_prompt: str, user_message: str, temperature: float = 0.7, max_tokens: int = 2048) -> str:
    return chat_multi(
        [{"role": "system", "content": system_prompt}, {"role": "user", "content": user_message}],
        temperature=temperature,
        max_tokens=max_tokens,
    )


def chat_json(system_prompt: str, user_message: str, temperature: float = 0.3,
              max_tokens: int = 2048, model: str | None = None) -> dict:
    """Chat completion constrained to a JSON object response."""
    response = openai_client().chat.completions.create(
        model=model or settings.OPENAI_CHAT_MODEL,
        messages=[{"role": "system", "content": system_prompt}, {"role": "user", "content": user_message}],
        temperature=temperature,
        max_tokens=max_tokens,
        response_format={"type": "json_object"},
    )
    parsed = json.loads(response.choices[0].message.content or "{}")
    return parsed if isinstance(parsed, dict) else {}


def chat_with_images(system_prompt: str, user_message: str, image_urls: list[str], temperature: float = 0.5) -> str:
    """Send text plus up to five images to the (vision-capable) chat model."""
    content: list[dict] = [{"type": "text", "text": user_message}]
    content += [{"type": "image_url", "image_url": {"url": url, "detail": "low"}} for url in image_urls[:5]]
    return chat_multi(
        [{"role": "system", "content": system_prompt}, {"role": "user", "content": content}],
        temperature=temperature,
        max_tokens=1024,
    )


def parse_json_value(raw: str):
    """Parse a JSON value from an LLM reply, tolerating ``` fences. Returns None when invalid."""
    text = (raw or "").strip()
    if text.startswith("```"):
        text = text.split("\n", 1)[-1].rsplit("```", 1)[0].strip()
    try:
        return json.loads(text)
    except (json.JSONDecodeError, TypeError):
        return None
