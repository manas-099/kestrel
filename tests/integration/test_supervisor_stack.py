"""Integration tests: the supervisor stack assembled with real adapters.

Real pieces: InMemoryTaskRegistry, InMemoryConversation, TaskManager, LLMChain,
HandleMessageUseCase, GeneralSubagent. Fakes stand in only for the external
IO edges (LLM backends, the opencode worker, the Telegram notifier).
"""

from __future__ import annotations

import asyncio
import itertools
import re
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

from kestrel.application.handle_message import LLM_UNAVAILABLE_REPLY, HandleMessageUseCase
from kestrel.application.task_manager import TaskManager, busy_message
from kestrel.domain.exceptions import LLMClientError
from kestrel.domain.models import ChatMessage, TaskStatus
from kestrel.infrastructure.llm.chain import LLMChain
from kestrel.infrastructure.state.in_memory_conversation import InMemoryConversation
from kestrel.infrastructure.state.in_memory_registry import InMemoryTaskRegistry
from kestrel.infrastructure.subagents.general import (
    PHASE_THINKING,
    PHASE_WRITING,
    GeneralSubagent,
)
from tests.helpers import (
    FakeLLM,
    FakeSubagent,
    RecordingNotifier,
    ok_after,
    wait_until,
)

NOW = datetime(2026, 1, 1, 12, 0, 0, tzinfo=timezone.utc)


class Clock:
    def __init__(self) -> None:
        self.now = NOW

    def __call__(self) -> datetime:
        return self.now

    def advance(self, **kwargs) -> None:
        self.now += timedelta(**kwargs)


def build_stack(
    *,
    openrouter: FakeLLM | None = None,
    groq: FakeLLM | None = None,
    opencode=None,
    general=None,
    max_turns: int = 12,
) -> SimpleNamespace:
    clock = Clock()
    registry = InMemoryTaskRegistry(clock=clock)
    conversation = InMemoryConversation(max_turns=max_turns)
    notifier = RecordingNotifier()

    openrouter = openrouter if openrouter is not None else FakeLLM([], backend_name="openrouter")
    groq = groq if groq is not None else FakeLLM([], backend_name="groq")
    chain = LLMChain(
        role="supervisor",
        order=["openrouter", "groq"],
        backends={"openrouter": openrouter, "groq": groq},
    )
    opencode = (
        opencode
        if opencode is not None
        else FakeSubagent("opencode", "Job search", min_seconds=600, max_seconds=2400)
    )
    general = general if general is not None else GeneralSubagent(delay_seconds=0.01)
    subagents = {"opencode": opencode, "general": general}

    counter = itertools.count(1)
    tasks = TaskManager(
        registry=registry,
        subagents=subagents,
        notifier=notifier,
        id_factory=lambda: f"run-{next(counter)}",
    )
    use_case = HandleMessageUseCase(
        llm=chain,
        registry=registry,
        tasks=tasks,
        conversation=conversation,
        subagents=subagents,
        max_tokens=800,
        temperature=0.2,
        clock=clock,
    )
    return SimpleNamespace(
        clock=clock,
        registry=registry,
        conversation=conversation,
        notifier=notifier,
        openrouter=openrouter,
        groq=groq,
        chain=chain,
        opencode=opencode,
        general=general,
        subagents=subagents,
        tasks=tasks,
        use_case=use_case,
    )


def task_id_from(reply: str) -> str:
    match = re.search(r"\(task ([^)]+)\)", reply)
    assert match, f"no task id in reply: {reply!r}"
    return match.group(1)


# --------------------------------------------------------------------------- #
# chat                                                                           #
# --------------------------------------------------------------------------- #
async def test_owner_chat_round_trip_goes_through_chain_and_keeps_history():
    openrouter = FakeLLM(
        [
            '{"action": "chat", "message": "Hi! Ask me for a job search."}',
            '{"action": "chat", "message": "Still here."}',
        ],
        backend_name="openrouter",
    )
    stack = build_stack(openrouter=openrouter)

    first = await stack.use_case.execute("hello")
    second = await stack.use_case.execute("what can you do?")

    assert first == "Hi! Ask me for a job search."
    assert second == "Still here."
    assert stack.chain.last_backend_used == "openrouter"
    assert len(stack.openrouter.calls) == 2
    assert stack.groq.calls == []
    assert [(m.role, m.content) for m in stack.conversation.recent()] == [
        ("user", "hello"),
        ("assistant", "Hi! Ask me for a job search."),
        ("user", "what can you do?"),
        ("assistant", "Still here."),
    ]
    assert stack.openrouter.calls[1]["turns"] == [
        ChatMessage(role="user", content="hello"),
        ChatMessage(role="assistant", content="Hi! Ask me for a job search."),
        ChatMessage(role="user", content="what can you do?"),
    ]
    assert stack.registry.active() is None
    assert stack.notifier.messages == []


async def test_model_plain_text_reply_is_returned_as_chat():
    stack = build_stack(openrouter=FakeLLM(["Just a plain answer."], backend_name="openrouter"))

    assert await stack.use_case.execute("hi") == "Just a plain answer."
    assert stack.registry.active() is None
    assert stack.conversation.recent()[-1].content == "Just a plain answer."


async def test_conversation_history_is_capped_between_messages():
    stack = build_stack(
        openrouter=FakeLLM(
            [
                '{"action": "chat", "message": "a1"}',
                '{"action": "chat", "message": "a2"}',
                '{"action": "chat", "message": "a3"}',
            ],
            backend_name="openrouter",
        ),
        max_turns=1,
    )

    for text in ("u1", "u2", "u3"):
        await stack.use_case.execute(text)

    assert stack.openrouter.calls[2]["turns"] == [
        ChatMessage(role="user", content="u2"),
        ChatMessage(role="assistant", content="a2"),
        ChatMessage(role="user", content="u3"),
    ]
    assert [(m.role, m.content) for m in stack.conversation.recent()] == [
        ("user", "u3"),
        ("assistant", "a3"),
    ]


# --------------------------------------------------------------------------- #
# job search lifecycle and live status                                           #
# --------------------------------------------------------------------------- #
async def test_job_search_lifecycle_answers_status_from_live_state_and_notifies_once():
    gate = asyncio.Event()
    link = "https://gemini.google.com/share/abc123"
    opencode = FakeSubagent(
        "opencode",
        "Job search",
        min_seconds=600,
        max_seconds=2400,
        behavior=ok_after(
            ["opening Gemini", "waiting for the Deep Research report"],
            result=f"Done. Your job search page:\n{link}",
            wait=gate,
        ),
    )
    stack = build_stack(
        openrouter=FakeLLM(
            [
                '{"action": "start_job_search"}',
                '{"action": "chat", "message": "It is waiting for the Deep Research report."}',
                '{"action": "chat", "message": "Here is the link."}',
            ],
            backend_name="openrouter",
        ),
        opencode=opencode,
    )
    try:
        start = await stack.use_case.execute("find me remote AI jobs")

        assert start.startswith("Started job search (task run-1).")
        assert "Typical duration: 10 to 40 min." in start
        assert stack.registry.active().status is TaskStatus.RUNNING
        await wait_until(
            lambda: stack.registry.active() is not None
            and stack.registry.active().phase == "waiting for the Deep Research report"
        )
        assert opencode.runs == [("run-1", "find me remote AI jobs")]
        assert stack.notifier.messages == []

        stack.clock.advance(minutes=6)
        status_reply = await stack.use_case.execute("what are you doing?")

        assert status_reply == "It is waiting for the Deep Research report."
        assert stack.registry.active().phase == "waiting for the Deep Research report"
        status_prompt = stack.openrouter.calls[1]["system_prompt"]
        assert (
            "ACTIVE TASK: Job search (task run-1, subagent 'opencode') is running for 6 min."
            in status_prompt
        )
        assert "Current phase: waiting for the Deep Research report." in status_prompt
        assert "Typical total duration: 10 to 40 min." in status_prompt
        assert "LAST FINISHED TASK" not in status_prompt
        assert stack.notifier.messages == []

        gate.set()
        await wait_until(lambda: bool(stack.notifier.messages))

        assert stack.notifier.messages == [f"Done. Your job search page:\n{link}"]
        finished = stack.registry.last_finished()
        assert finished.id == "run-1"
        assert finished.status is TaskStatus.SUCCEEDED
        assert finished.result == f"Done. Your job search page:\n{link}"
        assert stack.registry.active() is None

        stack.clock.advance(minutes=1)
        link_reply = await stack.use_case.execute("send me the link")

        assert link_reply == "Here is the link."
        final_prompt = stack.openrouter.calls[2]["system_prompt"]
        assert "ACTIVE TASK: none - nothing is running right now." in final_prompt
        assert (
            "LAST FINISHED TASK: Job search (task run-1, subagent 'opencode') "
            "finished successfully in 6 min."
        ) in final_prompt
        assert f"Result: Done. Your job search page:\n{link}" in final_prompt
        assert len(stack.notifier.messages) == 1
        assert not stack.groq.calls
    finally:
        gate.set()
        await stack.tasks.shutdown()


async def test_task_can_be_started_again_after_the_previous_one_finished():
    stack = build_stack(
        openrouter=FakeLLM(
            [
                '{"action": "start_job_search", "query": "first search"}',
                '{"action": "start_job_search", "query": "second search"}',
            ],
            backend_name="openrouter",
        )
    )
    try:
        first = await stack.use_case.execute("first")
        assert "(task run-1)" in first
        await wait_until(lambda: len(stack.notifier.messages) == 1)
        assert stack.registry.active() is None

        second = await stack.use_case.execute("second")
        assert "(task run-2)" in second
        await wait_until(lambda: len(stack.notifier.messages) == 2)

        assert stack.opencode.runs == [("run-1", "first search"), ("run-2", "second search")]
        assert stack.notifier.messages == ["Done: first search", "Done: second search"]
        assert stack.registry.last_finished().id == "run-2"
    finally:
        await stack.tasks.shutdown()


async def test_refused_job_search_is_reported_without_starting_a_task():
    opencode = FakeSubagent(
        "opencode",
        "Job search",
        problem="system_prompt.md is empty. Add your job search prompt.",
        min_seconds=600,
        max_seconds=2400,
    )
    stack = build_stack(
        openrouter=FakeLLM(['{"action": "start_job_search"}'], backend_name="openrouter"),
        opencode=opencode,
    )

    reply = await stack.use_case.execute("find jobs")

    assert reply == (
        "I can't start job search right now: system_prompt.md is empty. "
        "Add your job search prompt."
    )
    assert opencode.runs == []
    assert stack.registry.active() is None
    assert stack.registry.last_finished() is None
    assert stack.notifier.messages == []
    assert stack.conversation.recent()[-1].content == reply


# --------------------------------------------------------------------------- #
# busy enforcement                                                              #
# --------------------------------------------------------------------------- #
async def test_model_cannot_start_a_second_task_while_one_is_running():
    gate = asyncio.Event()
    general = FakeSubagent(
        "general",
        "General task",
        behavior=ok_after(["working"], result="first done", wait=gate),
    )
    opencode = FakeSubagent("opencode", "Job search", min_seconds=600, max_seconds=2400)
    stack = build_stack(
        openrouter=FakeLLM(
            [
                '{"action": "start_task", "subagent": "general", "task": "first task"}',
                '{"action": "start_job_search"}',
                '{"action": "start_task", "subagent": "general", "task": "second task"}',
            ],
            backend_name="openrouter",
        ),
        general=general,
        opencode=opencode,
    )
    try:
        first = await stack.use_case.execute("do the first task")
        assert first.startswith("Started general task (task run-1).")
        await wait_until(
            lambda: stack.registry.active() is not None
            and stack.registry.active().phase == "working"
        )
        active = stack.registry.active()

        second = await stack.use_case.execute("find jobs too")
        third = await stack.use_case.execute("and do a second task")

        assert second == busy_message(active)
        assert third == busy_message(active)
        assert "General task is already running (task run-1)." in second
        assert general.runs == [("run-1", "first task")]
        assert opencode.runs == []
        assert stack.registry.active().id == "run-1"
        assert stack.notifier.messages == []

        gate.set()
        await wait_until(lambda: bool(stack.notifier.messages))
        assert stack.notifier.messages == ["first done"]
        assert stack.registry.active() is None
    finally:
        gate.set()
        await stack.tasks.shutdown()


# --------------------------------------------------------------------------- #
# general subagent                                                               #
# --------------------------------------------------------------------------- #
async def test_general_task_completes_and_notifies_through_the_notifier():
    stack = build_stack(
        openrouter=FakeLLM(
            ['{"action": "start_task", "task": "summarise my notes"}'],
            backend_name="openrouter",
        ),
        general=GeneralSubagent(delay_seconds=0.01),
    )
    try:
        reply = await stack.use_case.execute("summarise my notes")

        assert reply.startswith("Started general task (task run-1).")
        assert "Typical duration: 1 sec to 3 sec." in reply

        await wait_until(lambda: bool(stack.notifier.messages), timeout=3)

        assert len(stack.notifier.messages) == 1
        message = stack.notifier.messages[0]
        assert message.startswith(
            "Done. [general placeholder] I received this task: summarise my notes."
        )
        finished = stack.registry.last_finished()
        assert finished.id == "run-1"
        assert finished.status is TaskStatus.SUCCEEDED
        assert finished.result == message
        assert finished.phase == PHASE_WRITING
        assert stack.registry.active() is None
    finally:
        await stack.tasks.shutdown()


async def test_cancel_decision_stops_a_running_general_task_without_notifying():
    stack = build_stack(
        openrouter=FakeLLM(
            [
                '{"action": "start_task", "subagent": "general", "task": "long placeholder task"}',
                '{"action": "cancel_task"}',
            ],
            backend_name="openrouter",
        ),
        general=GeneralSubagent(delay_seconds=5.0),
    )
    try:
        start_reply = await stack.use_case.execute("start a long task")
        assert start_reply.startswith("Started general task (task run-1).")
        await wait_until(
            lambda: stack.registry.active() is not None
            and stack.registry.active().phase == PHASE_THINKING
        )
        assert stack.registry.active().status is TaskStatus.RUNNING

        cancel_reply = await asyncio.wait_for(stack.use_case.execute("stop it"), timeout=5)

        assert cancel_reply == "Cancelled general task (task run-1)."
        snapshot = stack.registry.get("run-1")
        assert snapshot.status is TaskStatus.CANCELLED
        assert snapshot.finished_at is not None
        assert stack.registry.active() is None
        assert stack.notifier.messages == []
        assert stack.conversation.recent()[-1] == ChatMessage(
            role="assistant", content="Cancelled general task (task run-1)."
        )
    finally:
        await stack.tasks.shutdown()


async def test_unknown_subagent_decision_lists_registered_workers_and_starts_nothing():
    stack = build_stack(
        openrouter=FakeLLM(
            ['{"action": "start_task", "subagent": "researcher", "task": "look into x"}'],
            backend_name="openrouter",
        )
    )

    reply = await stack.use_case.execute("delegate this")

    assert reply == (
        "I don't have a subagent called 'researcher'. "
        "Available subagents: general, opencode."
    )
    assert stack.registry.active() is None
    assert stack.registry.last_finished() is None
    assert stack.opencode.runs == []
    assert stack.notifier.messages == []


# --------------------------------------------------------------------------- #
# LLM chain fallback and total outage                                            #
# --------------------------------------------------------------------------- #
async def test_groq_backend_is_used_when_openrouter_fails_then_primary_is_retried():
    openrouter = FakeLLM(
        [
            RuntimeError("openrouter rate limited"),
            '{"action": "chat", "message": "Back on primary."}',
        ],
        backend_name="openrouter",
    )
    groq = FakeLLM(
        ['{"action": "chat", "message": "Answered by fallback."}'],
        backend_name="groq",
    )
    stack = build_stack(openrouter=openrouter, groq=groq)

    assert await stack.use_case.execute("first") == "Answered by fallback."
    assert stack.chain.last_backend_used == "groq"
    assert len(openrouter.calls) == 1
    assert len(groq.calls) == 1
    assert "CURRENT TASK STATE:" in groq.calls[0]["system_prompt"]

    assert await stack.use_case.execute("second") == "Back on primary."
    assert stack.chain.last_backend_used == "openrouter"
    assert len(openrouter.calls) == 2
    assert len(groq.calls) == 1


async def test_all_llm_backends_down_returns_apology_and_records_history():
    openrouter = FakeLLM([LLMClientError("openrouter down")], backend_name="openrouter")
    groq = FakeLLM([RuntimeError("groq down")], backend_name="groq")
    stack = build_stack(openrouter=openrouter, groq=groq)

    reply = await stack.use_case.execute("hello?")

    assert reply == LLM_UNAVAILABLE_REPLY
    assert stack.chain.last_backend_used is None
    assert len(openrouter.calls) == 1
    assert len(groq.calls) == 1
    assert [(m.role, m.content) for m in stack.conversation.recent()] == [
        ("user", "hello?"),
        ("assistant", LLM_UNAVAILABLE_REPLY),
    ]
    assert stack.registry.active() is None
    assert stack.notifier.messages == []


async def test_fallback_backend_can_also_start_a_task():
    openrouter = FakeLLM([RuntimeError("down")], backend_name="openrouter")
    groq = FakeLLM(
        ['{"action": "start_job_search", "query": "fallback search"}'],
        backend_name="groq",
    )
    stack = build_stack(openrouter=openrouter, groq=groq)
    try:
        reply = await stack.use_case.execute("find jobs")

        assert reply.startswith("Started job search (task run-1).")
        assert stack.chain.last_backend_used == "groq"
        await wait_until(lambda: bool(stack.notifier.messages))
        assert stack.opencode.runs == [("run-1", "fallback search")]
        assert stack.notifier.messages == ["Done: fallback search"]
    finally:
        await stack.tasks.shutdown()


async def test_streaming_chat_and_non_streaming_job_search_through_real_chain():
    openrouter = FakeLLM(
        [
            '{"action": "chat", "message": "Streaming works end to end!"}',
            '{"action": "start_job_search", "task": "search jobs"}',
        ],
        backend_name="openrouter",
        chunk_size=5,
    )
    stack = build_stack(openrouter=openrouter)

    class FakeStream:
        def __init__(self):
            self.deltas: list[str] = []

        async def push(self, delta: str):
            self.deltas.append(delta)

    chat_stream = FakeStream()
    chat_reply = await stack.use_case.execute("hey", on_delta=chat_stream.push)
    assert chat_reply == "Streaming works end to end!"
    assert "".join(chat_stream.deltas) == chat_reply
    assert len(chat_stream.deltas) > 1

    job_stream = FakeStream()
    try:
        job_reply = await stack.use_case.execute("search jobs", on_delta=job_stream.push)
        assert job_reply.startswith("Started job search (task run-1).")
        assert job_stream.deltas == []
        await wait_until(lambda: bool(stack.notifier.messages))
    finally:
        await stack.tasks.shutdown()
