"""Regression: test LLM prompt markers stay aligned with api.prompts."""

import json

import pytest

from api import prompts as p
from .prompt_match import (
    MARKER_TO_PROMPT_ATTR,
    ROUTER,
    assert_markers_anchored,
    detect_role,
    PromptRole,
)


def test_every_marker_appears_in_its_production_prompt():
    errors = assert_markers_anchored()
    assert not errors, "\n".join(errors)


def test_router_prompt_requires_intent_and_plan_json_shape():
    text = p.RETRIEVAL_AGENT_PROMPT
    assert ROUTER in text
    assert '"intent"' in text
    assert '"plan"' in text
    assert "bulk_action" in text
    assert "period_label" in text


def test_label_and_priority_batch_prompts_use_count_placeholder():
    assert "{count}" in p.LABEL_BATCH_PROMPT
    assert "{count}" in p.PRIORITY_BATCH_PROMPT
    assert "{hint}" in p.PRIORITY_BATCH_PROMPT or "{preferences}" in p.PRIORITY_HINT


def test_meeting_extraction_expects_nullable_json_array():
    assert "{count}" in p.MEETING_EXTRACTION_PROMPT
    assert "null" in p.MEETING_EXTRACTION_PROMPT.lower()


def test_instant_replies_json_contract_is_appended_in_intelligence_flow():
    combined = p.INSTANT_REPLIES_PROMPT + p.INSTANT_REPLIES_JSON
    assert "positive" in combined and "neutral" in combined and "JSON array" in combined


def test_briefing_json_contract():
    assert "summaries" in p.BRIEFING_JSON
    assert "mailbox_id" in p.BRIEFING_JSON


def test_action_guide_lists_runtime_action_types_placeholder():
    assert "{action_types}" in p.ACTION_GUIDE
    assert "{meeting_now}" in p.ACTION_GUIDE


@pytest.mark.parametrize(
    "snippet,expected",
    [
        (p.RETRIEVAL_AGENT_PROMPT, PromptRole.ROUTER),
        (p.MAILBOX_SYSTEM_PROMPT.format(
            formatted_now="now",
            period="",
            folder_note="",
            preferences="",
            mailboxes="[]",
            contacts="[]",
            meetings="[]",
            pending_invites="[]",
            settings_summary="{}",
            answer_rules=p.ANSWER_RULES,
            action_guide="guide",
            email_count=0,
            context="ctx",
        ), PromptRole.MAILBOX),
        (p.GENERAL_PROMPT, PromptRole.GENERAL),
        (p.OFF_TOPIC_PROMPT, PromptRole.OFF_TOPIC),
        (p.LABEL_BATCH_PROMPT.format(rules_text="x", count=1), PromptRole.LABEL_BATCH),
    ],
)
def test_detect_role_matches_production_templates(snippet, expected):
    assert detect_role(snippet) == expected


def test_router_default_json_is_parseable():
    """Documentation of the fake router fallback contract used in tests."""
    sample = json.dumps(
        {
            "intent": "email",
            "plan": {
                "mode": "recent",
                "limit": 10,
                "fetch_all": False,
                "folder": "inbox",
            },
        }
    )
    parsed = json.loads(sample)
    assert parsed["intent"] in ("email", "general", "off_topic")