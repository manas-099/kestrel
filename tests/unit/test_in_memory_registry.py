"""Unit tests for the in-memory TaskRegistryPort adapter."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest

from kestrel.domain.models import TaskStatus
from kestrel.infrastructure.state.in_memory_registry import InMemoryTaskRegistry

NOW = datetime(2026, 1, 1, 12, 0, 0, tzinfo=timezone.utc)


class FakeClock:
    def __init__(self, start: datetime = NOW):
        self.now = start

    def __call__(self) -> datetime:
        return self.now

    def advance(self, **kwargs) -> None:
        self.now += timedelta(**kwargs)


def make_registry() -> tuple[InMemoryTaskRegistry, FakeClock]:
    clock = FakeClock()
    return InMemoryTaskRegistry(clock=clock), clock


def create_task(registry: InMemoryTaskRegistry, task_id: str = "t1", **overrides):
    kwargs = dict(
        task_id=task_id,
        subagent="opencode",
        title="Job search",
        request="find AI jobs",
        phase="queued",
        expected_min_seconds=600,
        expected_max_seconds=2400,
        log_path="runs/t1/opencode.log",
    )
    kwargs.update(overrides)
    return registry.create(**kwargs)


def test_create_returns_running_snapshot():
    registry, _ = make_registry()
    snapshot = create_task(registry)
    assert snapshot.id == "t1"
    assert snapshot.subagent == "opencode"
    assert snapshot.title == "Job search"
    assert snapshot.request == "find AI jobs"
    assert snapshot.phase == "queued"
    assert snapshot.status is TaskStatus.RUNNING
    assert snapshot.started_at == NOW
    assert snapshot.finished_at is None
    assert snapshot.result is None
    assert snapshot.error is None
    assert snapshot.expected_min_seconds == 600
    assert snapshot.expected_max_seconds == 2400
    assert snapshot.log_path == "runs/t1/opencode.log"
    assert registry.get("t1") == snapshot


def test_create_rejects_duplicate_id():
    registry, _ = make_registry()
    create_task(registry, "dup")
    with pytest.raises(ValueError, match="already exists"):
        create_task(registry, "dup")


def test_get_unknown_returns_none():
    registry, _ = make_registry()
    assert registry.get("missing") is None


def test_update_progress_changes_phase():
    registry, _ = make_registry()
    create_task(registry)
    registry.update_progress("t1", "opening Gemini")
    assert registry.get("t1").phase == "opening Gemini"
    registry.update_progress("t1", "waiting for the Deep Research report")
    assert registry.get("t1").phase == "waiting for the Deep Research report"
    assert registry.get("t1").status is TaskStatus.RUNNING


def test_update_progress_unknown_task_raises_key_error():
    registry, _ = make_registry()
    with pytest.raises(KeyError):
        registry.update_progress("missing", "anything")


def test_update_progress_is_noop_after_terminal_state():
    registry, _ = make_registry()
    create_task(registry)
    registry.mark_succeeded("t1", "Done.")
    registry.update_progress("t1", "late phase")
    assert registry.get("t1").phase == "queued"


def test_mark_succeeded_sets_status_result_and_timestamp():
    registry, clock = make_registry()
    create_task(registry)
    clock.advance(minutes=12)
    finished = registry.mark_succeeded("t1", "Done. https://g.co/kgs/x")
    assert finished.status is TaskStatus.SUCCEEDED
    assert finished.result == "Done. https://g.co/kgs/x"
    assert finished.error is None
    assert finished.finished_at == NOW + timedelta(minutes=12)
    assert registry.active() is None
    assert registry.last_finished() == finished


def test_mark_failed_sets_status_and_error():
    registry, clock = make_registry()
    create_task(registry)
    clock.advance(minutes=3)
    finished = registry.mark_failed("t1", "no page link was returned")
    assert finished.status is TaskStatus.FAILED
    assert finished.error == "no page link was returned"
    assert finished.result is None
    assert finished.finished_at == NOW + timedelta(minutes=3)
    assert registry.last_finished() == finished


def test_mark_cancelled_sets_status():
    registry, _ = make_registry()
    create_task(registry)
    finished = registry.mark_cancelled("t1")
    assert finished.status is TaskStatus.CANCELLED
    assert finished.finished_at is not None
    assert registry.active() is None
    assert registry.last_finished() == finished


def test_first_terminal_state_wins():
    registry, clock = make_registry()
    create_task(registry)
    clock.advance(minutes=1)
    first = registry.mark_failed("t1", "boom")
    clock.advance(minutes=5)
    assert registry.mark_succeeded("t1", "late success") == first
    assert registry.mark_cancelled("t1") == first
    assert registry.mark_failed("t1", "another") == first
    current = registry.get("t1")
    assert current.status is TaskStatus.FAILED
    assert current.error == "boom"
    assert current.finished_at == NOW + timedelta(minutes=1)


def test_marking_unknown_task_raises_key_error():
    registry, _ = make_registry()
    with pytest.raises(KeyError):
        registry.mark_succeeded("missing", "x")
    with pytest.raises(KeyError):
        registry.mark_failed("missing", "x")
    with pytest.raises(KeyError):
        registry.mark_cancelled("missing")


def test_active_returns_running_task_and_ignores_finished():
    registry, clock = make_registry()
    create_task(registry, "t1")
    create_task(registry, "t2", subagent="general", title="General task")
    assert registry.active().id == "t1"  # first running task in insertion order
    clock.advance(minutes=1)
    registry.mark_succeeded("t1", "done")
    assert registry.active().id == "t2"
    registry.mark_failed("t2", "boom")
    assert registry.active() is None


def test_last_finished_is_the_most_recently_finished_task():
    registry, clock = make_registry()
    create_task(registry, "t1")
    create_task(registry, "t2", subagent="general", title="General task")
    clock.advance(minutes=1)
    registry.mark_succeeded("t1", "first")
    clock.advance(minutes=1)
    registry.mark_failed("t2", "second")
    assert registry.last_finished().id == "t2"
    assert registry.last_finished().status is TaskStatus.FAILED


def test_last_finished_is_none_when_nothing_has_finished():
    registry, _ = make_registry()
    assert registry.last_finished() is None
    create_task(registry)
    assert registry.last_finished() is None
