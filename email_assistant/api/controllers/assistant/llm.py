
"""Helper functions for OpenAI chat, JSON responses, and image analysis."""

import json
from functools import lru_cache

from django.conf import settings
from openai import OpenAI


# --------------------------------------------------
# Initialize OpenAI Client
# --------------------------------------------------

@lru_cache(maxsize=1)
def openai_client() -> OpenAI:
    """Create and cache the OpenAI client."""

    client = OpenAI(
        api_key=settings.OPENAI_API_KEY
    )

    return client


# --------------------------------------------------
# Dynamic Model Resolution
# --------------------------------------------------

def resolve_model(
    model: str | None = None,
    tier: str | None = None,
) -> str:
    """Resolve the model name based on explicit model override or dynamic tier.

    Tiers:
    - 'fast': Low-latency, cost-efficient model (e.g. gpt-4o-mini) for routing,
              priority classification, auto-labeling, and instant reply options.
    - 'flagship': High-reasoning model (e.g. gpt-4o) for complex drafting,
                  deep thread summarization, and multi-turn email reasoning.
    """

    if model:
        return model

    if tier == "fast":
        return getattr(settings, "OPENAI_FAST_MODEL", None) or getattr(settings, "OPENAI_CHAT_MODEL", "gpt-4o-mini")

    if tier in ("flagship", "reasoning", "complex"):
        return getattr(settings, "OPENAI_FLAGSHIP_MODEL", None) or getattr(settings, "OPENAI_CHAT_MODEL", "gpt-4o")

    return getattr(settings, "OPENAI_CHAT_MODEL", "gpt-4o-mini")


# --------------------------------------------------
# Chat with Multiple Messages
# --------------------------------------------------

def chat_multi(
    messages: list[dict],
    temperature: float = 0.7,
    max_tokens: int = 2048,
    model: str | None = None,
    tier: str | None = None,
) -> str:
    """Send a conversation to the OpenAI chat model."""

    # Select model based on tier or explicit override
    selected_model = resolve_model(model, tier)

    # Request chat completion
    response = openai_client().chat.completions.create(
        model=selected_model,
        messages=messages,
        temperature=temperature,
        max_tokens=max_tokens,
    )

    # Extract generated text
    content = response.choices[0].message.content

    return content or ""


# --------------------------------------------------
# Chat with Multiple Messages and Native Tools
# --------------------------------------------------

def chat_with_tools(
    messages: list[dict],
    tools: list[dict],
    temperature: float = 0.7,
    max_tokens: int = 2048,
    model: str | None = None,
    tier: str | None = None,
    tool_choice: str | dict = "auto",
) -> tuple[str, list[dict]]:
    """Send a conversation with native OpenAI tool calling support.

    Returns:
        tuple[str, list[dict]]: (reply_text, parsed_tool_calls)
        where each item in parsed_tool_calls is:
        {"id": "...", "name": "...", "arguments": dict}
    """

    # Select model based on tier or explicit override
    selected_model = resolve_model(model, tier)

    kwargs = {
        "model": selected_model,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
    }

    if tools:
        kwargs["tools"] = tools
        kwargs["tool_choice"] = tool_choice

    response = openai_client().chat.completions.create(**kwargs)

    message = response.choices[0].message
    content = getattr(message, "content", "") or ""
    tool_calls = getattr(message, "tool_calls", None) or []

    parsed_tool_calls = []

    for tool_call in tool_calls:
        function = getattr(tool_call, "function", None)
        if not function:
            continue

        func_name = getattr(function, "name", "")
        raw_args = getattr(function, "arguments", "{}")

        try:
            if isinstance(raw_args, str):
                parsed_args = json.loads(raw_args or "{}")
            elif isinstance(raw_args, dict):
                parsed_args = raw_args
            else:
                parsed_args = {}
        except (json.JSONDecodeError, TypeError):
            parsed_args = {}

        parsed_tool_calls.append({
            "id": getattr(tool_call, "id", ""),
            "name": func_name,
            "arguments": parsed_args,
        })

    return content, parsed_tool_calls


# --------------------------------------------------
# Chat Stream (Token by Token)
# --------------------------------------------------

def chat_stream(
    messages: list[dict],
    temperature: float = 0.7,
    max_tokens: int = 2048,
    model: str | None = None,
    tier: str | None = None,
):
    """Yield text tokens from the OpenAI model in real-time."""

    selected_model = resolve_model(model, tier)

    response = openai_client().chat.completions.create(
        model=selected_model,
        messages=messages,
        temperature=temperature,
        max_tokens=max_tokens,
        stream=True,
    )

    for chunk in response:
        if not chunk.choices:
            continue

        delta = chunk.choices[0].delta
        content = getattr(delta, "content", None)

        if content:
            yield content


# --------------------------------------------------
# Chat with Native Tools Stream (SSE Token & Tool Delivery)
# --------------------------------------------------

def chat_with_tools_stream(
    messages: list[dict],
    tools: list[dict],
    temperature: float = 0.7,
    max_tokens: int = 2048,
    model: str | None = None,
    tier: str | None = None,
    tool_choice: str | dict = "auto",
):
    """Yield tokens and accumulated tool calls from OpenAI in real-time.

    Yields:
        ("delta", token_str) for each generated text token.
        ("tool_calls", parsed_tool_calls_list) after streaming finishes.
    """

    selected_model = resolve_model(model, tier)

    kwargs = {
        "model": selected_model,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
        "stream": True,
    }

    if tools:
        kwargs["tools"] = tools
        kwargs["tool_choice"] = tool_choice

    response = openai_client().chat.completions.create(**kwargs)

    tool_call_accumulators: dict[int, dict] = {}

    for chunk in response:
        if not chunk.choices:
            continue

        delta = chunk.choices[0].delta

        # Yield text token immediately
        content = getattr(delta, "content", None)
        if content:
            yield ("delta", content)

        # Accumulate tool call fragments
        tool_calls = getattr(delta, "tool_calls", None) or []
        for tc in tool_calls:
            idx = getattr(tc, "index", 0)
            if idx not in tool_call_accumulators:
                tool_call_accumulators[idx] = {
                    "id": getattr(tc, "id", "") or "",
                    "name": getattr(getattr(tc, "function", None), "name", "") or "",
                    "arguments": "",
                }
            if getattr(tc, "id", None):
                tool_call_accumulators[idx]["id"] = tc.id
            if getattr(tc, "function", None):
                func = tc.function
                if getattr(func, "name", None):
                    tool_call_accumulators[idx]["name"] = func.name
                if getattr(func, "arguments", None):
                    tool_call_accumulators[idx]["arguments"] += func.arguments

    parsed_tool_calls = []
    for item in tool_call_accumulators.values():
        raw_args = item.get("arguments", "{}")
        try:
            parsed_args = json.loads(raw_args or "{}")
        except (json.JSONDecodeError, TypeError):
            parsed_args = {}

        parsed_tool_calls.append({
            "id": item.get("id", ""),
            "name": item.get("name", ""),
            "arguments": parsed_args,
        })

    yield ("tool_calls", parsed_tool_calls)


# --------------------------------------------------
# Chat with System and User Messages
# --------------------------------------------------

def chat(
    system_prompt: str,
    user_message: str,
    temperature: float = 0.7,
    max_tokens: int = 2048,
    model: str | None = None,
    tier: str | None = None,
) -> str:
    """Generate a response using system and user prompts."""

    messages = [
        {
            "role": "system",
            "content": system_prompt,
        },
        {
            "role": "user",
            "content": user_message,
        },
    ]

    return chat_multi(
        messages,
        temperature=temperature,
        max_tokens=max_tokens,
        model=model,
        tier=tier,
    )


# --------------------------------------------------
# Generate Structured JSON Response
# --------------------------------------------------

def chat_json(
    system_prompt: str,
    user_message: str,
    temperature: float = 0.3,
    max_tokens: int = 2048,
    model: str | None = None,
    tier: str | None = None,
) -> dict:
    """Generate a chat completion constrained to a JSON object."""

    selected_model = resolve_model(model, tier)

    messages = [
        {
            "role": "system",
            "content": system_prompt,
        },
        {
            "role": "user",
            "content": user_message,
        },
    ]

    response = openai_client().chat.completions.create(
        model=selected_model,
        messages=messages,
        temperature=temperature,
        max_tokens=max_tokens,
        response_format={
            "type": "json_object"
        },
    )

    content = response.choices[0].message.content or "{}"
    parsed = json.loads(content)

    if isinstance(parsed, dict):
        return parsed

    return {}


# --------------------------------------------------
# Chat with Images
# --------------------------------------------------

def chat_with_images(
    system_prompt: str,
    user_message: str,
    image_urls: list[str],
    temperature: float = 0.5,
    max_tokens: int = 1024,
    model: str | None = None,
    tier: str | None = None,
) -> str:
    """Send text and up to five images to the chat model."""

    # Start with the user's text message
    content: list[dict] = [
        {
            "type": "text",
            "text": user_message,
        }
    ]

    # Include only the first five images
    for url in image_urls[:5]:

        content.append({
            "type": "image_url",
            "image_url": {
                "url": url,
                "detail": "low",
            },
        })

    # Prepare conversation messages
    messages = [
        {
            "role": "system",
            "content": system_prompt,
        },
        {
            "role": "user",
            "content": content,
        },
    ]

    # Generate response
    return chat_multi(
        messages,
        temperature=temperature,
        max_tokens=max_tokens,
        model=model,
        tier=tier,
    )


# --------------------------------------------------
# Parse JSON from LLM Response
# --------------------------------------------------

def parse_json_value(raw: str):
    """Parse JSON, allowing Markdown code fences."""

    # Clean response text
    text = (raw or "").strip()

    # Remove Markdown code fences if present
    if text.startswith("```"):

        text = (
            text.split("\n", 1)[-1]
            .rsplit("```", 1)[0]
            .strip()
        )

    # Parse JSON
    try:
        return json.loads(text)

    except (json.JSONDecodeError, TypeError):
        return None
