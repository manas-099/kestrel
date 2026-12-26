"""Unit tests for HandleMessageUseCase with fake LLM/worker/notifier ports."""

from __future__ import annotations

import asyncio
import itertools
import json
import re
from datetime import datetime, timezone
from types import SimpleNamespace

import pytest

from kestrel.application.handle_message import LLM_UNAVAILABLE_REPLY, HandleMessageUseCase
from kestrel.application.status import format_range
from kestrel.application.task_manager import TaskManager, busy_message
from kestrel.domain.exceptions import LLMClientError
from kestrel.domain.models import ChatMessage, TaskStatus
from kestrel.domain.ports import SubagentOutcome
from kestrel.infrastructure.state.in_memory_conversation import InMemoryConversation
from kestrel.infrastructure.state.in_memory_registry import InMemoryTaskRegistry
from tests.helpers import (
    FakeLLM,
    FakeSubagent,
    RecordingNotifier,
    ok_after,
    wait_until,
)

NOW = datetime(2026, 1, 1, 12, 0, 0, tzinfo=timezone.utc)
EMPTY_REPLY = "I can only read text messages right now."


def build(
    *,
    replies=(),
    subagents: dict | None = None,
    registry: InMemoryTaskRegistry | None = None,
    conversation: InMemoryConversation | None = None,
    notifier: RecordingNotifier | None = None,
    ids: bool = True,
) -> SimpleNamespace:
    registry = registry if registry is not None else InMemoryTaskRegistry()
    if subagents is None:
        subagents = {
            "opencode": FakeSubagent("opencode", "Job search", min_seconds=600, max_seconds=2400),
            "general": FakeSubagent("general", "General task"),
        }
    notifier = notifier if notifier is not None else RecordingNotifier()
    conversation = conversation if conversation is not None else InMemoryConversation(max_turns=12)
    llm = FakeLLM(list(replies), backend_name="supervisor")
    counter = itertools.count(1)
    tasks = TaskManager(
        registry=registry,
        subagents=subagents,
        notifier=notifier,
        id_factory=(lambda: f"task-{next(counter)}") if ids else None,
    )
    use_case = HandleMessageUseCase(
        llm=llm,
        registry=registry,
        tasks=tasks,
        conversation=conversation,
        subagents=subagents,
        max_tokens=456,
        temperature=0.15,
        clock=lambda: NOW,
    )
    return SimpleNamespace(
        use_case=use_case,
        llm=llm,
        registry=registry,
        notifier=notifier,
        subagents=subagents,
        tasks=tasks,
        conversation=conversation,
    )


def task_id_from(reply: str) -> str:
    match = re.search(r"\(task ([^)]+)\)", reply)
    assert match, f"no task id in reply: {reply!r}"
    return match.group(1)


def running_task(registry: InMemoryTaskRegistry, task_id: str = "running-1", **overrides) -> None:
    kwargs = dict(
        task_id=task_id,
        subagent="general",
        title="General task",
        request="already busy",
        phase="thinking",
        expected_min_seconds=10,
        expected_max_seconds=60,
    )
    kwargs.update(overrides)
    registry.create(**kwargs)


# --------------------------------------------------------------------------- #
# input validation and audit history                                             #
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("blank", ["", "   ", "\n\t ", None])
async def test_blank_messages_get_a_short_refusal_without_calling_the_llm(blank):
    stack = build(replies=[])
    reply = await stack.use_case.execute(blank)

    assert reply == EMPTY_REPLY
    assert stack.llm.calls == []
    assert stack.conversation.recent() == []


async def test_chat_reply_is_returned_and_the_exchange_is_recorded():
    stack = build(replies=['{"action": "chat", "message": "  Hi there!  "}'])
    reply = await stack.use_case.execute("  hello  ")

    assert reply == "Hi there!"
    assert [(m.role, m.content) for m in stack.conversation.recent()] == [
        ("user", "hello"),
        ("assistant", "Hi there!"),
    ]


async def test_llm_receives_prompt_state_and_owner_turn():
    stack = build(replies=['{"action": "chat", "message": "Hello."}'])
    await stack.use_case.execute("hey")

    assert len(stack.llm.calls) == 1
    call = stack.llm.calls[0]
    assert call["response_format"] is None
    assert call["max_tokens"] == 456
    assert call["temperature"] == 0.15
    assert call["turns"] == [ChatMessage(role="user", content="hey")]
    prompt = call["system_prompt"]
    assert "CURRENT TASK STATE:\nACTIVE TASK: none - nothing is running right now." in prompt
    assert "CURRENT TIME: 2026-01-01 12:00 UTC" in prompt
    assert "AVAILABLE SUBAGENTS:" in prompt
    assert "- opencode (Job search): fake opencode subagent" in prompt
    assert "- general (General task): fake general subagent" in prompt


async def test_history_is_sent_back_on_the_next_message():
    stack = build(
        replies=[
            '{"action": "chat", "message": "Hello!"}',
            '{"action": "chat", "message": "Still here."}',
        ]
    )
    assert await stack.use_case.execute("hi") == "Hello!"
    assert await stack.use_case.execute("you there?") == "Still here."

    first_turns, second_turns = (call["turns"] for call in stack.llm.calls)
    assert first_turns == [ChatMessage(role="user", content="hi")]
    assert second_turns == [
        ChatMessage(role="user", content="hi"),
        ChatMessage(role="assistant", content="Hello!"),
        ChatMessage(role="user", content="you there?"),
    ]
    assert len(stack.conversation.recent()) == 4


async def test_plain_prose_from_the_model_is_sent_as_chat_without_actions():
    stack = build(replies=["I'm just chatting, no JSON here."])
    reply = await stack.use_case.execute("tell me a joke")

    assert reply == "I'm just chatting, no JSON here."
    assert stack.registry.active() is None
    assert stack.conversation.recent()[-1] == ChatMessage(
        role="assistant", content="I'm just chatting, no JSON here."
    )


async def test_unknown_action_with_a_message_is_salvaged_as_chat():
    stack = build(replies=['{"action": "launch_rocket", "message": "I cannot do that."}'])
    reply = await stack.use_case.execute("launch")
    assert reply == "I cannot do that."
    assert stack.registry.active() is None


# --------------------------------------------------------------------------- #
# LLM failures                                                                   #
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize(
    "error",
    [LLMClientError("all backends failed"), RuntimeError("unexpected client bug")],
    ids=["llm-client-error", "unexpected-exception"],
)
async def test_llm_failure_returns_apology_and_still_records_the_exchange(error):
    stack = build()
    stack.llm.error = error

    reply = await stack.use_case.execute("hello?")

    assert reply == LLM_UNAVAILABLE_REPLY
    assert len(stack.llm.calls) == 1
    assert stack.registry.active() is None
    assert [(m.role, m.content) for m in stack.conversation.recent()] == [
        ("user", "hello?"),
        ("assistant", LLM_UNAVAILABLE_REPLY),
    ]


# --------------------------------------------------------------------------- #
# start_job_search                                                               #
# --------------------------------------------------------------------------- #
async def test_start_job_search_falls_back_to_the_owner_message_as_request():
    stack = build(replies=['{"action": "start_job_search"}'])
    opencode = stack.subagents["opencode"]
    try:
        reply = await stack.use_case.execute("please find remote AI jobs")

        task_id = task_id_from(reply)
        assert reply.startswith(f"Started job search (task {task_id}).")
        assert "Typical duration: 10 to 40 min." in reply
        assert "I'll message you here when it's done." in reply
        await wait_until(lambda: bool(stack.notifier.messages))
        assert opencode.runs == [(task_id, "please find remote AI jobs")]
        assert stack.registry.last_finished().status is TaskStatus.SUCCEEDED
        assert stack.notifier.messages == ["Done: please find remote AI jobs"]
    finally:
        await stack.tasks.shutdown()


async def test_start_job_search_uses_explicit_query_when_present():
    stack = build(replies=['{"action": "start_job_search", "query": "  remote rust jobs  "}'])
    opencode = stack.subagents["opencode"]
    try:
        reply = await stack.use_case.execute("find something")
        task_id = task_id_from(reply)
        await wait_until(lambda: bool(stack.notifier.messages))
        assert opencode.runs == [(task_id, "remote rust jobs")]
    finally:
        await stack.tasks.shutdown()


async def test_start_job_search_refused_while_another_task_is_running():
    stack = build(replies=['{"action": "start_job_search"}'])
    running_task(stack.registry)
    opencode = stack.subagents["opencode"]

    reply = await stack.use_case.execute("also find jobs")

    assert reply == busy_message(stack.registry.get("running-1"))
    assert "General task is already running (task running-1)" in reply
    assert opencode.runs == []
    assert stack.registry.active().id == "running-1"
    assert stack.conversation.recent()[-1].content == reply


# --------------------------------------------------------------------------- #
# start_task                                                                     #
# --------------------------------------------------------------------------- #
async def test_start_task_runs_the_requested_subagent_with_the_task_text():
    stack = build(
        replies=['{"action": "start_task", "subagent": "General", "task": "  research flights  "}']
    )
    general = stack.subagents["general"]
    opencode = stack.subagents["opencode"]
    try:
        reply = await stack.use_case.execute("research flights please")

        task_id = task_id_from(reply)
        assert reply.startswith(f"Started general task (task {task_id}).")
        assert f"Typical duration: {format_range(10, 60)}." in reply
        await wait_until(lambda: bool(stack.notifier.messages))
        assert general.runs == [(task_id, "research flights")]
        assert opencode.runs == []
        assert stack.notifier.messages == ["Done: research flights"]
    finally:
        await stack.tasks.shutdown()


async def test_start_task_defaults_to_the_general_subagent():
    stack = build(replies=['{"action": "start_task", "task": "do something"}'])
    general = stack.subagents["general"]
    try:
        reply = await stack.use_case.execute("do something")
        task_id = task_id_from(reply)
        await wait_until(lambda: bool(stack.notifier.messages))
        assert general.runs == [(task_id, "do something")]
    finally:
        await stack.tasks.shutdown()


async def test_start_task_unknown_subagent_is_refused():
    stack = build(
        replies=['{"action": "start_task", "subagent": "Researcher", "task": "find things"}']
    )

    reply = await stack.use_case.execute("have the researcher look")

    assert reply == "I don't have a subagent called 'researcher'. Available subagents: general, opencode."
    assert stack.registry.active() is None
    assert stack.registry.last_finished() is None
    for subagent in stack.subagents.values():
        assert subagent.runs == []
    assert stack.notifier.messages == []
    assert stack.conversation.recent()[-1].content == reply


async def test_start_task_missing_task_asks_for_details():
    stack = build(replies=['{"action": "start_task", "subagent": "general"}'])

    reply = await stack.use_case.execute("do something")

    assert reply == "What exactly should the task do? Please tell me the task."
    assert stack.registry.active() is None
    for subagent in stack.subagents.values():
        assert subagent.runs == []
    assert stack.conversation.recent()[-1].content == reply


async def test_start_task_refused_while_another_task_is_running():
    stack = build(
        replies=['{"action": "start_task", "subagent": "general", "task": "second task"}']
    )
    running_task(stack.registry, task_id="running-1")

    reply = await stack.use_case.execute("start another")

    assert reply == busy_message(stack.registry.get("running-1"))
    assert stack.subagents["general"].runs == []
    assert stack.registry.active().id == "running-1"


# --------------------------------------------------------------------------- #
# cancel_task                                                                    #
# --------------------------------------------------------------------------- #
async def test_cancel_task_with_nothing_running_says_so():
    stack = build(replies=['{"action": "cancel_task"}'])

    reply = await stack.use_case.execute("stop it")

    assert reply == "Nothing is running right now, so there is nothing to cancel."
    assert stack.conversation.recent()[-1].content == reply


async def test_cancel_task_stops_the_running_task_and_does_not_notify():
    started = asyncio.Event()
    cleaned_up = False

    async def blocking(task_id, request, report):
        nonlocal cleaned_up
        report("blocking phase")
        started.set()
        try:
            await asyncio.sleep(30)
        finally:
            cleaned_up = True
        return SubagentOutcome(ok=True, result="never delivered")

    general = FakeSubagent("general", "General task", behavior=blocking)
    stack = build(
        replies=[
            '{"action": "start_task", "subagent": "general", "task": "long task"}',
            '{"action": "cancel_task"}',
        ],
        subagents={"general": general},
    )
    try:
        start_reply = await stack.use_case.execute("run a long task")
        task_id = task_id_from(start_reply)
        await asyncio.wait_for(started.wait(), timeout=2)
        assert stack.registry.active().id == task_id

        reply = await asyncio.wait_for(stack.use_case.execute("stop it"), timeout=5)

        assert reply == f"Cancelled general task (task {task_id})."
        assert cleaned_up is True
        assert stack.registry.get(task_id).status is TaskStatus.CANCELLED
        assert stack.registry.active() is None
        assert stack.notifier.messages == []
        assert stack.conversation.recent()[-1].content == reply
    finally:
        await stack.tasks.shutdown()


@pytest.mark.parametrize("returns_snapshot", [False, True], ids=["cancel-returned-none", "still-running"])
async def test_cancel_task_reports_when_the_task_did_not_stop_in_time(returns_snapshot):
    registry = InMemoryTaskRegistry()
    running_task(registry, task_id="t1")
    stub_result = registry.get("t1") if returns_snapshot else None
    stub = SimpleNamespace(
        cancel=_async_return(stub_result),
        start=_async_return("should not be called"),
    )
    conversation = InMemoryConversation()
    use_case = HandleMessageUseCase(
        llm=FakeLLM(['{"action": "cancel_task"}']),
        registry=registry,
        tasks=stub,  # type: ignore[arg-type]
        conversation=conversation,
        subagents={},
        clock=lambda: NOW,
    )

    reply = await use_case.execute("stop it")

    assert reply == (
        "I tried to cancel general task (task t1), but it did not stop in time. "
        "It may still finish on its own."
    )
    assert conversation.recent()[-1].content == reply


def _async_return(value):
    async def call(*args, **kwargs):
        return value

    return call


# --------------------------------------------------------------------------- #
# live state in the prompt                                                       #
# --------------------------------------------------------------------------- #
async def test_prompt_contains_live_phase_of_a_running_task():
    gate = asyncio.Event()
    general = FakeSubagent(
        "general",
        "General task",
        behavior=ok_after(["waiting on the gate"], result="gated done", wait=gate),
    )
    stack = build(
        replies=[
            '{"action": "start_task", "subagent": "general", "task": "gated task"}',
            '{"action": "chat", "message": "It is waiting on the gate."}',
        ],
        subagents={"general": general},
    )
    try:
        await stack.use_case.execute("start the gated task")
        await wait_until(lambda: stack.registry.active() is not None and stack.registry.active().phase == "waiting on the gate")

        reply = await stack.use_case.execute("what is it doing?")

        assert reply == "It is waiting on the gate."
        second_prompt = stack.llm.calls[1]["system_prompt"]
        assert "ACTIVE TASK: General task (task task-1, subagent 'general') is running for 0 sec." in second_prompt
        assert "Current phase: waiting on the gate." in second_prompt
        assert f"Typical total duration: {format_range(10, 60)}." in second_prompt
    finally:
        gate.set()
    await wait_until(lambda: bool(stack.notifier.messages))
    assert stack.notifier.messages == ["gated done"]
    assert stack.registry.active() is None


# --------------------------------------------------------------------------- #
# streaming                                                                    #
# --------------------------------------------------------------------------- #
async def test_chat_reply_is_streamed_and_final_matches():
    reply = json.dumps({"action": "chat", "message": "Hello there, how are you?"})
    stack = build(replies=[reply])
    stack.llm.chunk_size = 4
    deltas: list[str] = []

    async def on_delta(d: str):
        deltas.append(d)

    result = await stack.use_case.execute("hi", on_delta=on_delta)
    assert result == "Hello there, how are you?"
    assert "".join(deltas) == result
    assert len(deltas) > 1
    assert stack.conversation.recent()[-1].content == result


async def test_start_job_search_produces_zero_deltas():
    reply = json.dumps({"action": "start_job_search", "task": "find jobs"})
    stack = build(replies=[reply])
    stack.llm.chunk_size = 5
    deltas: list[str] = []

    async def on_delta(d: str):
        deltas.append(d)

    try:
        result = await stack.use_case.execute("find jobs", on_delta=on_delta)
        assert result.startswith("Started job search (task task-1).")
        assert deltas == []
        await wait_until(lambda: bool(stack.notifier.messages))
    finally:
        await stack.tasks.shutdown()


async def test_mid_stream_failure_after_text_returns_partial_with_ellipsis():
    reply = json.dumps({"action": "chat", "message": "Hello world from Kestrel"})
    # chunk_size=6 -> {"acti | on": " | chat", |  "mess | age":  | "Hello |  world...
    stack = build(replies=[reply])
    stack.llm.chunk_size = 6
    stack.llm.fail_after_chunks = 7
    deltas: list[str] = []

    async def on_delta(d: str):
        deltas.append(d)

    result = await stack.use_case.execute("hi", on_delta=on_delta)
    assert result.endswith(" ...")
    assert '{"action"' not in result
    assert "".join(deltas) + " ..." == result
    assert stack.conversation.recent()[-1].content == result


async def test_stream_failure_before_any_text_returns_unavailable_reply():
    stack = build(replies=[LLMClientError("down")])
    deltas: list[str] = []

    async def on_delta(d: str):
        deltas.append(d)

    result = await stack.use_case.execute("hi", on_delta=on_delta)
    assert result == LLM_UNAVAILABLE_REPLY
    assert deltas == []
