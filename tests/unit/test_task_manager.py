"""Unit tests for TaskManager: background start, busy checks, cancel, notify."""

from __future__ import annotations

import asyncio
import itertools
import re

import pytest

from kestrel.application.task_manager import TaskManager, busy_message
from kestrel.domain.models import TaskStatus
from kestrel.domain.ports import SubagentOutcome
from kestrel.infrastructure.state.in_memory_registry import InMemoryTaskRegistry
from tests.helpers import (
    FakeSubagent,
    RecordingNotifier,
    fail_after,
    ok_after,
    wait_until,
)


def build(subagents=None, *, notifier=None, ids: bool = True):
    registry = InMemoryTaskRegistry()
    if subagents is None:
        subagents = {
            "opencode": FakeSubagent("opencode", "Job search", min_seconds=600, max_seconds=2400),
            "general": FakeSubagent("general", "General task"),
        }
    if notifier is None:
        notifier = RecordingNotifier()
    counter = itertools.count(1)
    id_factory = (lambda: f"task-{next(counter)}") if ids else None
    tasks = TaskManager(registry=registry, subagents=subagents, notifier=notifier, id_factory=id_factory)
    return tasks, registry, notifier, subagents


def extract_task_id(reply: str) -> str:
    match = re.search(r"\(task ([^)]+)\)", reply)
    assert match, f"no task id in reply: {reply!r}"
    return match.group(1)


# --------------------------------------------------------------------------- #
# start() validation                                                           #
# --------------------------------------------------------------------------- #
async def test_start_unknown_subagent_lists_available_names():
    tasks, registry, notifier, _ = build()
    reply = await tasks.start("researcher", "find something")
    assert "don't have a subagent called 'researcher'" in reply
    assert "Available: general, opencode." in reply
    assert registry.active() is None
    assert notifier.messages == []


async def test_start_unknown_subagent_with_no_registered_subagents():
    tasks, _, _, _ = build(subagents={})
    reply = await tasks.start("anything", "x")
    assert "Available: none." in reply


async def test_start_refuses_when_validate_reports_a_problem():
    general = FakeSubagent("general", "General task", problem="system_prompt.md is empty.")
    tasks, registry, notifier, _ = build(subagents={"general": general})

    reply = await tasks.start("general", "do it")

    assert reply == "I can't start general task right now: system_prompt.md is empty."
    assert registry.active() is None
    assert registry.get("task-1") is None
    assert general.runs == []
    assert notifier.messages == []


# --------------------------------------------------------------------------- #
# successful and failing runs                                                   #
# --------------------------------------------------------------------------- #
async def test_start_success_runs_in_background_and_notifies_on_finish():
    tasks, registry, notifier, subagents = build()
    reply = await tasks.start("opencode", "find AI jobs")

    task_id = extract_task_id(reply)
    assert reply.startswith(f"Started job search (task {task_id}).")
    assert "Typical duration: 10 to 40 min." in reply
    assert "I'll message you here when it's done." in reply

    await wait_until(lambda: bool(notifier.messages))
    finished = registry.last_finished()
    assert finished.id == task_id
    assert finished.status is TaskStatus.SUCCEEDED
    assert finished.result == "Done: find AI jobs"
    assert notifier.messages == ["Done: find AI jobs"]
    assert subagents["opencode"].runs == [(task_id, "find AI jobs")]
    assert registry.active() is None


async def test_progress_phases_are_stored_in_the_registry_while_running():
    registry = InMemoryTaskRegistry()
    seen_phases: list[str] = []

    async def behavior(task_id, request, report):
        report("opening Gemini")
        seen_phases.append(registry.get(task_id).phase)
        report("waiting for the Deep Research report")
        seen_phases.append(registry.get(task_id).phase)
        return SubagentOutcome(ok=True, result="Done.")

    general = FakeSubagent("general", "General task", behavior=behavior)
    tasks = TaskManager(
        registry=registry,
        subagents={"general": general},
        notifier=RecordingNotifier(),
        id_factory=itertools.count(1).__next__,
    )
    await tasks.start("general", "x")
    await wait_until(lambda: registry.last_finished() is not None)
    assert seen_phases == ["opening Gemini", "waiting for the Deep Research report"]
    assert general.phase_log == ["opening Gemini", "waiting for the Deep Research report"]


async def test_running_snapshot_starts_in_queued_phase():
    gate = asyncio.Event()
    general = FakeSubagent("general", "General task", behavior=ok_after(["working"], result="ok", wait=gate))
    tasks, registry, notifier, _ = build(subagents={"general": general})
    try:
        reply = await tasks.start("general", "x")
        task_id = extract_task_id(reply)
        snapshot = registry.get(task_id)
        assert snapshot.status is TaskStatus.RUNNING
        assert snapshot.phase in ("queued", "working")
        assert snapshot.request == "x"
        assert snapshot.subagent == "general"
        assert snapshot.title == "General task"
    finally:
        gate.set()
    await wait_until(lambda: bool(notifier.messages))


async def test_start_returns_busy_message_while_another_task_is_running():
    gate = asyncio.Event()
    general = FakeSubagent("general", "General task", behavior=ok_after(["working"], result="done", wait=gate))
    tasks, registry, notifier, _ = build(subagents={"general": general})
    try:
        first_reply = await tasks.start("general", "first")
        task_id = extract_task_id(first_reply)
        await wait_until(lambda: bool(general.runs))
        second_reply = await tasks.start("general", "second")
        active = registry.get(task_id)
        assert second_reply == busy_message(active)
        assert "General task is already running" in second_reply
        assert task_id in second_reply
        assert "cancel" in second_reply
        assert general.runs == [(task_id, "first")]
    finally:
        gate.set()
    await wait_until(lambda: bool(notifier.messages))
    assert general.runs == [(task_id, "first")]


async def test_failure_outcome_marks_failed_and_notifies_failure():
    general = FakeSubagent("general", "General task", behavior=fail_after(error="no page link was returned"))
    tasks, registry, notifier, _ = build(subagents={"general": general})

    await tasks.start("general", "x")
    await wait_until(lambda: bool(notifier.messages))

    finished = registry.last_finished()
    assert finished.status is TaskStatus.FAILED
    assert finished.error == "no page link was returned"
    assert notifier.messages == ["General task failed: no page link was returned"]


async def test_failure_outcome_without_error_uses_default_reason():
    general = FakeSubagent(
        "general", "General task",
        behavior=lambda tid, req, report: _async_value(SubagentOutcome(ok=False, error=None)),
    )
    tasks, registry, notifier, _ = build(subagents={"general": general})

    await tasks.start("general", "x")
    await wait_until(lambda: bool(notifier.messages))

    assert registry.last_finished().error == "the subagent failed without a reason"
    assert notifier.messages == ["General task failed: the subagent failed without a reason"]


async def test_success_outcome_without_result_uses_done_default():
    general = FakeSubagent(
        "general", "General task",
        behavior=lambda tid, req, report: _async_value(SubagentOutcome(ok=True, result=None)),
    )
    tasks, registry, notifier, _ = build(subagents={"general": general})

    await tasks.start("general", "x")
    await wait_until(lambda: bool(notifier.messages))

    assert registry.last_finished().result == "Done."
    assert notifier.messages == ["Done."]


async def test_subagent_crash_is_caught_and_reported_as_failure():
    async def exploding_behavior(task_id, request, report):
        raise RuntimeError("boom")

    general = FakeSubagent("general", "General task", behavior=exploding_behavior)
    tasks, registry, notifier, _ = build(subagents={"general": general})

    await tasks.start("general", "x")
    await wait_until(lambda: bool(notifier.messages))

    finished = registry.last_finished()
    assert finished.status is TaskStatus.FAILED
    assert finished.error == "unexpected error: boom"
    assert notifier.messages == ["General task failed: unexpected error: boom"]


async def test_notifier_failure_does_not_undo_task_success():
    general = FakeSubagent("general", "General task")
    tasks, registry, notifier, _ = build(subagents={"general": general}, notifier=RecordingNotifier(fail=True))

    await tasks.start("general", "x")
    await wait_until(lambda: registry.last_finished() is not None)
    await asyncio.sleep(0.02)  # let the notifier exception path run

    assert registry.last_finished().status is TaskStatus.SUCCEEDED
    assert notifier.messages == []


# --------------------------------------------------------------------------- #
# task ids                                                                      #
# --------------------------------------------------------------------------- #
async def test_duplicate_generated_ids_get_a_numeric_suffix():
    general = FakeSubagent("general", "General task")
    tasks, registry, notifier, _ = build(subagents={"general": general}, ids=False)
    tasks._id_factory = lambda: "fixed"

    first = extract_task_id(await tasks.start("general", "one"))
    assert first == "fixed"
    await wait_until(lambda: bool(notifier.messages) and registry.active() is None)

    notifier.messages.clear()
    second = extract_task_id(await tasks.start("general", "two"))
    assert second == "fixed-2"
    await wait_until(lambda: bool(notifier.messages) and registry.active() is None)

    notifier.messages.clear()
    third = extract_task_id(await tasks.start("general", "three"))
    assert third == "fixed-3"
    await wait_until(lambda: bool(notifier.messages))


async def test_default_task_id_has_timestamp_shape():
    general = FakeSubagent("general", "General task")
    tasks = TaskManager(
        registry=InMemoryTaskRegistry(),
        subagents={"general": general},
        notifier=RecordingNotifier(),
    )
    reply = await tasks.start("general", "x")
    assert re.search(r"\(task \d{8}-\d{6}\)", reply)
    await wait_until(lambda: general.runs)


# --------------------------------------------------------------------------- #
# cancel()                                                                      #
# --------------------------------------------------------------------------- #
async def test_cancel_running_task_stops_it_and_does_not_notify():
    started = asyncio.Event()
    cleaned_up = False

    async def blocking(task_id, request, report):
        nonlocal cleaned_up
        report("blocking")
        started.set()
        try:
            await asyncio.sleep(30)
        finally:
            cleaned_up = True
        return SubagentOutcome(ok=True, result="should never get here")

    general = FakeSubagent("general", "General task", behavior=blocking)
    tasks, registry, notifier, _ = build(subagents={"general": general})

    reply = await tasks.start("general", "long task")
    task_id = extract_task_id(reply)
    await asyncio.wait_for(started.wait(), timeout=2)
    assert registry.active().id == task_id

    cancelled = await asyncio.wait_for(tasks.cancel(task_id), timeout=5)

    assert cancelled.status is TaskStatus.CANCELLED
    assert cancelled.finished_at is not None
    assert cleaned_up is True
    assert registry.active() is None
    assert registry.last_finished().status is TaskStatus.CANCELLED
    assert notifier.messages == []


async def test_cancel_unknown_or_terminal_task_returns_none():
    general = FakeSubagent("general", "General task")
    tasks, registry, notifier, _ = build(subagents={"general": general})

    assert await tasks.cancel("missing") is None

    reply = await tasks.start("general", "quick")
    task_id = extract_task_id(reply)
    await wait_until(lambda: registry.last_finished() is not None)
    assert await tasks.cancel(task_id) is None


async def test_cancel_marks_cancelled_when_coroutine_never_started():
    class NeverStartedRegistry:
        pass

    # A cancelled background task that never reached its first await still has
    # a RUNNING registry entry; cancel() must convert it to CANCELLED.
    registry = InMemoryTaskRegistry()
    registry.create(
        task_id="ghost",
        subagent="general",
        title="General task",
        request="x",
        phase="queued",
        expected_min_seconds=10,
        expected_max_seconds=60,
    )
    tasks = TaskManager(registry=registry, subagents={}, notifier=RecordingNotifier())
    cancelled = await tasks.cancel("ghost")
    assert cancelled.status is TaskStatus.CANCELLED
    assert registry.active() is None


# --------------------------------------------------------------------------- #
# shutdown()                                                                    #
# --------------------------------------------------------------------------- #
async def test_shutdown_cancels_all_running_tasks():
    started = asyncio.Event()

    async def blocking(task_id, request, report):
        report("blocking")
        started.set()
        await asyncio.sleep(30)
        return SubagentOutcome(ok=True, result="never")

    general = FakeSubagent("general", "General task", behavior=blocking)
    tasks, registry, notifier, _ = build(subagents={"general": general})

    reply = await tasks.start("general", "x")
    task_id = extract_task_id(reply)
    await asyncio.wait_for(started.wait(), timeout=2)

    await tasks.shutdown()

    assert registry.get(task_id).status is TaskStatus.CANCELLED
    assert registry.active() is None
    assert notifier.messages == []


async def test_shutdown_with_nothing_running_is_a_noop():
    tasks, _, notifier, _ = build()
    await tasks.shutdown()
    assert notifier.messages == []


async def _async_value(value):
    return value
