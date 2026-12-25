"""Unit tests for parsing the supervisor LLM's raw reply into a decision."""

from __future__ import annotations

import pytest

from kestrel.application.decisions import MAX_CHAT_CHARS, parse_supervisor_decision
from kestrel.domain.models import SupervisorAction


def test_plain_chat_json():
    decision = parse_supervisor_decision('{"action": "chat", "message": "Hi there!"}')
    assert decision.action is SupervisorAction.CHAT
    assert decision.message == "Hi there!"


def test_chat_with_surrounding_whitespace():
    decision = parse_supervisor_decision('\n  {"action":"chat","message":"  Hello  "}  \n')
    assert decision.action is SupervisorAction.CHAT
    assert decision.message == "Hello"


def test_chat_action_is_case_insensitive():
    decision = parse_supervisor_decision('{"action": "CHAT", "message": "Hey"}')
    assert decision.action is SupervisorAction.CHAT
    assert decision.message == "Hey"


def test_chat_without_message_falls_back_to_okay():
    decision = parse_supervisor_decision('{"action": "chat"}')
    assert decision.action is SupervisorAction.CHAT
    assert decision.message == "Okay."


def test_chat_with_blank_message_falls_back_to_okay():
    decision = parse_supervisor_decision('{"action": "chat", "message": "   "}')
    assert decision.action is SupervisorAction.CHAT
    assert decision.message == "Okay."


def test_start_job_search_without_query():
    decision = parse_supervisor_decision('{"action": "start_job_search"}')
    assert decision.action is SupervisorAction.START_JOB_SEARCH
    assert decision.task == ""


def test_start_job_search_reads_query_or_task():
    assert parse_supervisor_decision('{"action":"start_job_search","query":"remote AI roles"}').task == "remote AI roles"
    assert parse_supervisor_decision('{"action":"start_job_search","task":"delhi jobs"}').task == "delhi jobs"


def test_start_task_reads_subagent_and_task():
    decision = parse_supervisor_decision(
        '{"action": "start_task", "subagent": "General", "task": "  research flights  "}'
    )
    assert decision.action is SupervisorAction.START_TASK
    assert decision.subagent == "general"
    assert decision.task == "research flights"


def test_start_task_defaults_subagent_to_general():
    decision = parse_supervisor_decision('{"action": "start_task", "task": "do something"}')
    assert decision.action is SupervisorAction.START_TASK
    assert decision.subagent == "general"
    assert decision.task == "do something"


def test_start_task_missing_task_is_empty():
    decision = parse_supervisor_decision('{"action": "start_task", "subagent": "general"}')
    assert decision.action is SupervisorAction.START_TASK
    assert decision.task == ""


def test_cancel_task():
    decision = parse_supervisor_decision('{"action": "cancel_task"}')
    assert decision.action is SupervisorAction.CANCEL_TASK


def test_json_inside_code_fence_with_prose():
    raw = 'Sure, here is my decision:\n```json\n{"action": "chat", "message": "Done"}\n```\nThanks!'
    decision = parse_supervisor_decision(raw)
    assert decision.action is SupervisorAction.CHAT
    assert decision.message == "Done"


def test_prose_before_and_after_json_object():
    raw = 'Thinking... {"action": "start_task", "subagent": "general", "task": "x"} trailing text'
    decision = parse_supervisor_decision(raw)
    assert decision.action is SupervisorAction.START_TASK
    assert decision.task == "x"


def test_braces_inside_string_values_do_not_break_extraction():
    raw = '{"action": "chat", "message": "Use {braces} like this \\"ok\\""}'
    decision = parse_supervisor_decision(raw)
    assert decision.action is SupervisorAction.CHAT
    assert decision.message == 'Use {braces} like this "ok"'


def test_skips_invalid_json_object_and_finds_later_valid_one():
    raw = 'note {not json} then {"action": "cancel_task"}'
    decision = parse_supervisor_decision(raw)
    assert decision.action is SupervisorAction.CANCEL_TASK


def test_plain_text_without_json_becomes_chat():
    decision = parse_supervisor_decision("Just a plain reply.")
    assert decision.action is SupervisorAction.CHAT
    assert decision.message == "Just a plain reply."


def test_fenced_plain_text_is_cleaned():
    raw = "```\nHello from a plain reply\n```"
    decision = parse_supervisor_decision(raw)
    assert decision.action is SupervisorAction.CHAT
    assert decision.message == "Hello from a plain reply"


def test_empty_or_whitespace_reply_gives_apology():
    for raw in ("", "   ", None):
        decision = parse_supervisor_decision(raw)  # type: ignore[arg-type]
        assert decision.action is SupervisorAction.CHAT
        assert "could not come up with a reply" in decision.message


def test_empty_code_fence_becomes_okay():
    decision = parse_supervisor_decision("```\n```")
    assert decision.action is SupervisorAction.CHAT
    assert decision.message == "Okay."


def test_unknown_action_with_message_is_treated_as_chat():
    decision = parse_supervisor_decision('{"action": "launch_rocket", "message": "I cannot do that."}')
    assert decision.action is SupervisorAction.CHAT
    assert decision.message == "I cannot do that."


def test_unknown_action_without_message_falls_back_to_raw_text():
    decision = parse_supervisor_decision('{"action": "launch_rocket"}')
    assert decision.action is SupervisorAction.CHAT
    assert '{"action": "launch_rocket"}' in decision.message


def test_incomplete_json_is_treated_as_plain_text():
    raw = '{"action": "chat", "message": "unterminated'
    decision = parse_supervisor_decision(raw)
    assert decision.action is SupervisorAction.CHAT
    assert decision.message == raw


def test_long_chat_message_is_truncated():
    long_message = "a" * (MAX_CHAT_CHARS + 100)
    decision = parse_supervisor_decision(f'{{"action": "chat", "message": "{long_message}"}}')
    assert decision.action is SupervisorAction.CHAT
    assert len(decision.message) <= MAX_CHAT_CHARS
    assert decision.message.endswith("...")
    assert len(decision.message) == MAX_CHAT_CHARS


@pytest.mark.parametrize("raw", ['[]', 'null', '"just a string"', "123"])
def test_non_object_json_is_treated_as_plain_text(raw):
    decision = parse_supervisor_decision(raw)
    assert decision.action is SupervisorAction.CHAT
    assert decision.message == raw
