"""Turn raw email bodies (plain text or HTML) into readable plain text."""

import re
from html import unescape

_INVISIBLE_BLOCKS = re.compile(r"<(style|script|head)[^>]*>.*?</\1>", re.IGNORECASE | re.DOTALL)
_LINE_BREAK_TAGS = re.compile(r"<\s*(br|/p|/div|/tr|/li|/h[1-6])[^>]*>", re.IGNORECASE)


def clean_email_body(raw: str) -> str:
    """Strip HTML, shorten long tracking URLs and normalise whitespace."""
    if not raw or not raw.strip():
        return ""
    text = _INVISIBLE_BLOCKS.sub(" ", raw)
    text = _LINE_BREAK_TAGS.sub("\n", text)
    text = re.sub(r"<[^>]+>", " ", text)
    text = unescape(text)
    text = re.sub(r"https?://[^\s\])\"]{50,}", "[link]", text)
    text = re.sub(r"[ \t ]+", " ", text)
    text = re.sub(r" *\n *", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()
