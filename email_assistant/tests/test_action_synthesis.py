from api.controllers.assistant.action_synthesis import (
    infer_command_action,
    synthesize_draft_action,
)


def test_infer_untrash_restore_action():
    assert infer_command_action("untrash all emials") == "restore_to_inbox"


def test_infer_trash_from_typo_message():
    assert infer_command_action("trash all emials come from google") == "trash_email"


def test_synthesize_trash_when_senders_in_plan():
    plan = {"senders": ["google"], "bulk_action": False, "folder": "inbox"}
    draft = synthesize_draft_action("trash all emails from google", plan, [])

    assert draft is not None
    assert draft["type"] == "trash_email"
    assert draft["senders"] == ["google"]


def test_synthesize_skips_when_no_command():
    plan = {"senders": ["google"], "bulk_action": False}
    draft = synthesize_draft_action("how many emails from google?", plan, [{"_id": "1"}])
    assert draft is None