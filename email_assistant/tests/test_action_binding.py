"""Retrieval plan and fetched docs are bound to executable actions."""

from datetime import datetime, timezone

from api.controllers.assistant.action_binding import bind_actions_to_retrieval


def test_mark_read_gets_ids_from_retrieved_docs():
    today = datetime(2026, 12, 17, 12, 0, tzinfo=timezone.utc)
    plan = {
        "period_label": "today",
        "folder": "inbox",
        "date_from": today.replace(hour=0),
        "date_to": today.replace(hour=23),
        "bulk_action": False,
    }
    docs = [{"_id": "e1"}, {"_id": "e2"}]
    actions = [{"type": "mark_read", "read": False}]

    bound = bind_actions_to_retrieval(actions, docs, plan, "mbox-1")[0]

    assert bound["email_ids"] == ["e1", "e2"]
    assert "read" not in bound
    assert bound["mailbox_id"] == "mbox-1"
    assert bound["period_label"] == "today"


def test_explicit_email_id_is_not_replaced():
    plan = {"period_label": "today", "bulk_action": False}
    docs = [{"_id": "e1"}]
    actions = [{"type": "mark_read", "email_id": "keep-me"}]

    bound = bind_actions_to_retrieval(actions, docs, plan, None)[0]

    assert bound["email_id"] == "keep-me"
    assert "email_ids" not in bound


def test_plan_dates_merge_when_only_keywords_set():
    start = datetime(2026, 12, 17, 0, 0, tzinfo=timezone.utc)
    end = datetime(2026, 12, 17, 23, 59, tzinfo=timezone.utc)
    plan = {
        "folder": "inbox",
        "date_from": start,
        "date_to": end,
        "bulk_action": False,
    }
    actions = [{"type": "archive_email", "keywords": "budget"}]

    bound = bind_actions_to_retrieval(actions, [], plan, None)[0]

    assert bound["keywords"] == "budget"
    assert bound["date_from"] == start.isoformat()
    assert bound["date_to"] == end.isoformat()


def test_sender_scope_replaces_address_even_without_retrieved_docs():
    plan = {"senders": ["google"], "bulk_action": False}
    actions = [{
        "type": "trash_email",
        "from_email": "no-reply@accounts.google.com",
    }]

    bound = bind_actions_to_retrieval(actions, [], plan, None)[0]

    assert bound["senders"] == ["google"]
    assert "from_email" not in bound


def test_narrow_from_email_replaced_by_retrieved_sender_scope():
    plan = {"senders": ["google"], "bulk_action": False}
    docs = [{"_id": "g1"}, {"_id": "g2"}]
    actions = [{
        "type": "trash_email",
        "from_email": "no-reply@accounts.google.com",
    }]

    bound = bind_actions_to_retrieval(actions, docs, plan, None)[0]

    assert bound["email_ids"] == ["g1", "g2"]
    assert "from_email" not in bound


def test_whole_inbox_actions_are_untouched():
    plan = {"bulk_action": False}
    docs = [{"_id": "e1"}]
    actions = [{"type": "mark_all_read"}]

    bound = bind_actions_to_retrieval(actions, docs, plan, None)[0]

    assert "email_ids" not in bound