"""Unit tests for the supervisor system prompt builder."""

from __future__ import annotations

from datetime import datetime, timezone

from kestrel.application.prompts import build_supervisor_system_prompt
from kestrel.domain.ports import SubagentInfo

NOW = datetime(2026, 3, 5, 9, 7, tzinfo=timezone.utc)

SUBAGENTS = [
    SubagentInfo(
        name="opencode",
        title="Job search",
        description="Runs the browser job-search worker.",
        expected_min_seconds=600,
        expected_max_seconds=2400,
    ),
    SubagentInfo(
        name="general",
        title="General task",
        description="General-purpose worker.",
        expected_min_seconds=2,
        expected_max_seconds=6,
    ),
]


def build(state_text: str = "ACTIVE TASK: none - nothing is running right now.", **overrides) -> str:
    kwargs = dict(state_text=state_text, subagents=SUBAGENTS, now=NOW)
    kwargs.update(overrides)
    return build_supervisor_system_prompt(**kwargs)


def test_identifies_the_agent_as_kestrel():
    prompt = build()
    assert "You are Kestrel, a supervisor agent" in prompt
    assert "Telegram" in prompt


def test_includes_current_time_in_utc():
    assert "CURRENT TIME: 2026-03-05 09:07 UTC" in build()


def test_embeds_the_state_block_verbatim():
    state = (
        "ACTIVE TASK: Job search (task run-1, subagent 'opencode') is running for 6 min. "
        "Current phase: waiting for the Deep Research report.\n"
        "LAST FINISHED TASK: Job search (task run-0, subagent 'opencode') failed after 2 min. "
        "Reason: boom"
    )
    prompt = build(state_text=state)
    assert "CURRENT TASK STATE:\n" + state + "\n" in prompt


def test_lists_subagents_in_order_with_name_title_and_description():
    prompt = build()
    assert "AVAILABLE SUBAGENTS:\n" in prompt
    lines = prompt.splitlines()
    opencode_line = "- opencode (Job search): Runs the browser job-search worker."
    general_line = "- general (General task): General-purpose worker."
    assert opencode_line in lines
    assert general_line in lines
    assert lines.index(opencode_line) < lines.index(general_line)


def test_no_subagents_uses_placeholder_line():
    prompt = build(subagents=[])
    assert "AVAILABLE SUBAGENTS:\n- (none registered)\n" in prompt


def test_lists_every_action_and_the_json_only_contract():
    prompt = build()
    for action in ('"action": "chat"', '"action": "start_job_search"', '"action": "start_task"', '"action": "cancel_task"'):
        assert action in prompt
    assert "Reply with ONLY one JSON object" in prompt
    assert "HOW TO REPLY" in prompt


def test_tells_the_model_to_answer_status_only_from_live_state():
    prompt = build()
    assert "Answer questions about the task ONLY from CURRENT TASK STATE above." in prompt
    assert "Never invent progress," in prompt
    assert "mention its current phase, how long it has been running and the typical total duration." in prompt


def test_includes_the_owner_examples():
    prompt = build()
    assert 'Owner: "hey do a job search" -> {"action": "start_job_search"}' in prompt
    assert 'Owner: "stop it" (while running) -> {"action": "cancel_task"}' in prompt


def test_builder_does_not_format_braces_inside_inserted_values():
    subagent = SubagentInfo(
        name="odd",
        title="Odd",
        description="mentions {braces} and {0}",
        expected_min_seconds=1,
        expected_max_seconds=2,
    )
    prompt = build(subagents=[subagent], state_text="state with {braces}")
    assert "- odd (Odd): mentions {braces} and {0}" in prompt
    assert "state with {braces}" in prompt


def test_prompt_is_rebuilt_from_arguments_not_cached():
    first = build(state_text="ACTIVE TASK: none - nothing is running right now.")
    second = build(state_text="ACTIVE TASK: something else")
    assert first != second
    assert "something else" not in first
