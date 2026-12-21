"""Map a user-facing sender token to a safe MongoDB filter."""

from __future__ import annotations

import re

_GENERIC_DOMAIN_LABELS = frozenset({
    "accounts",
    "email",
    "gmail",
    "googlemail",
    "hotmail",
    "icloud",
    "mail",
    "no-reply",
    "noreply",
    "notification",
    "notifications",
    "outlook",
    "proton",
    "yahoo",
})


def sender_brand_tokens(address: str) -> list[str]:
    """Derive searchable brand tokens from a concrete from-address."""
    raw = str(address or "").strip().lower()
    if not raw:
        return []
    if "@" not in raw:
        return [raw]
    domain = raw.split("@", 1)[1]
    tokens: list[str] = []
    for part in domain.split("."):
        if len(part) < 4:
            continue
        if part in _GENERIC_DOMAIN_LABELS:
            continue
        if part not in tokens:
            tokens.append(part)
    return tokens


def sender_clauses_from_tokens(tokens: list[str]) -> list[dict]:
    """One Mongo clause per sender token, combined with $or by the caller."""
    clauses: list[dict] = []
    for raw in tokens:
        clause = sender_filter_clause(str(raw).strip())
        if clause:
            clauses.append(clause)
    return clauses


def sender_filter_clause(sender: str) -> dict | None:
    """Build a clause matching a full address, domain, or name/brand token."""
    token = str(sender or "").strip()
    if not token:
        return None

    if "@" in token:
        pattern = f"^{re.escape(token)}$"
        return {"from_email": {"$regex": pattern, "$options": "i"}}

    if "." in token:
        domain = re.escape(token)
        return {
            "from_email": {
                "$regex": f"@{domain}$",
                "$options": "i",
            },
        }

    fragment = re.escape(token)
    return {
        "$or": [
            {"from_email": {"$regex": fragment, "$options": "i"}},
            {"from_name": {"$regex": fragment, "$options": "i"}},
        ],
    }