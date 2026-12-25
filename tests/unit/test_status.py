"""Unit tests for human-readable task status formatting."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

from kestrel.application.status import describe_state, describe_task, format_duration, format_range
from kestrel.domain.models import TaskSnapshot, TaskStatus

NOW = datetime(2026, 1, 1, 12, 0, 0, tzinfo=timezone.utc)


def snapshot(
    *,
    status: TaskStatus = TaskStatus.RUNNING,
    task_id: str = "t1",
    subagent: str = "opencode",
    title: str = "Job search",
    phase: str = "waiting for the Deep Research report",
    started_minutes_ago: float = 6,
    duration_minutes: float = 0,
    expected_min_seconds: int = 600,
    expected_max_seconds: int = 2400,
    result: str | None = None,
    error: str | None = None,
) -> TaskSnapshot:
    started = NOW - timedelta(minutes=started_minutes_ago)
    finished = started + timedelta(minutes=duration_minutes) if status is not TaskStatus.RUNNING else None
    return TaskSnapshot(
        id=task_id,
        subagent=subagent,
        title=title,
        request="find jobs",
        status=status,
        phase=phase,
        started_at=started,
        expected_min_seconds=expected_min_seconds,
        expected_max_seconds=expected_max_seconds,
        finished_at=finished,
        result=result,
        error=error,
    )


# --------------------------------------------------------------------------- #
# format_duration / format_range                                               #
# --------------------------------------------------------------------------- #
def test_format_duration_seconds():
    assert format_duration(0) == "0 sec"
    assert format_duration(59) == "59 sec"
    assert format_duration(59.6) == "1 min"  # rounds to 60


def test_format_duration_minutes():
    assert format_duration(60) == "1 min"
    assert format_duration(3599) == "59 min"


def test_format_duration_hours():
    assert format_duration(3600) == "1 h 00 min"
    assert format_duration(3660) == "1 h 01 min"
    assert format_duration(7320) == "2 h 02 min"


def test_format_duration_never_negative():
    assert format_duration(-50) == "0 sec"


def test_format_range_whole_minutes():
    assert format_range(600, 2400) == "10 to 40 min"
    assert format_range(120, 240) == "2 to 4 min"


def test_format_range_sorts_bounds():
    assert format_range(2400, 600) == "10 to 40 min"


def test_format_range_mixed_units():
    assert format_range(90, 150) == "1 min to 2 min"


def test_format_range_under_a_minute():
    assert format_range(10, 50) == "10 sec to 50 sec"


# --------------------------------------------------------------------------- #
# describe_task                                                                #
# --------------------------------------------------------------------------- #
def test_describe_running_task():
    text = describe_task(snapshot(started_minutes_ago=6), NOW)
    assert "Job search (task t1, subagent 'opencode')" in text
    assert "is running for 6 min." in text
    assert "Current phase: waiting for the Deep Research report." in text
    assert "Typical total duration: 10 to 40 min." in text
    assert "longer than the typical range" not in text


def test_describe_running_task_past_expected_range_notes_overdue():
    text = describe_task(snapshot(started_minutes_ago=45, phase="creating the shareable web page"), NOW)
    assert "is running for 45 min." in text
    assert "Current phase: creating the shareable web page." in text
    assert "It has been running longer than the typical range and may finish soon." in text


def test_describe_running_task_at_exact_upper_bound_is_not_overdue():
    # elapsed == expected_max_seconds -> not strictly longer yet
    text = describe_task(snapshot(started_minutes_ago=40), NOW)
    assert "longer than the typical range" not in text


def test_describe_succeeded_task_includes_duration_and_result():
    text = describe_task(
        snapshot(
            status=TaskStatus.SUCCEEDED,
            started_minutes_ago=20,
            duration_minutes=12,
            result="Done. Your job search page:\nhttps://gemini.google.com/share/abc",
        ),
        NOW,
    )
    assert "finished successfully in 12 min." in text
    assert "Result: Done. Your job search page:\nhttps://gemini.google.com/share/abc" in text


def test_describe_succeeded_task_without_result_uses_placeholder():
    text = describe_task(snapshot(status=TaskStatus.SUCCEEDED, started_minutes_ago=5, duration_minutes=2), NOW)
    assert "Result: done (no text result)" in text


def test_describe_failed_task_includes_reason():
    text = describe_task(
        snapshot(status=TaskStatus.FAILED, started_minutes_ago=10, duration_minutes=4, error="no page link was returned"),
        NOW,
    )
    assert "failed after 4 min." in text
    assert "Reason: no page link was returned" in text


def test_describe_failed_task_without_reason_uses_placeholder():
    text = describe_task(snapshot(status=TaskStatus.FAILED, started_minutes_ago=10, duration_minutes=1), NOW)
    assert "Reason: unknown error" in text


def test_describe_cancelled_task():
    text = describe_task(snapshot(status=TaskStatus.CANCELLED, started_minutes_ago=5, duration_minutes=3), NOW)
    assert "was cancelled after 3 min." in text
    assert "Result:" not in text
    assert "Reason:" not in text


# --------------------------------------------------------------------------- #
# describe_state                                                               #
# --------------------------------------------------------------------------- #
def test_describe_state_idle():
    text = describe_state(None, None, NOW)
    assert text == "ACTIVE TASK: none - nothing is running right now."


def test_describe_state_with_running_task_only():
    text = describe_state(snapshot(task_id="run-1"), None, NOW)
    lines = text.splitlines()
    assert len(lines) == 1
    assert lines[0].startswith("ACTIVE TASK: ")
    assert "Current phase: waiting for the Deep Research report." in lines[0]


def test_describe_state_with_active_and_previous_finished_task():
    active = snapshot(task_id="run-2", phase="creating the shareable web page", started_minutes_ago=3)
    finished = snapshot(
        task_id="run-1",
        status=TaskStatus.SUCCEEDED,
        started_minutes_ago=45,
        duration_minutes=20,
        result="Done. Link: https://g.co/kgs/abc",
    )
    text = describe_state(active, finished, NOW)
    lines = text.splitlines()
    assert len(lines) == 2
    assert lines[0].startswith("ACTIVE TASK: ") and "task run-2" in lines[0]
    assert lines[1].startswith("LAST FINISHED TASK: ")
    assert "finished successfully in 20 min." in lines[1]
    assert "https://g.co/kgs/abc" in lines[1]


def test_describe_state_with_only_last_finished_task():
    finished = snapshot(task_id="run-9", status=TaskStatus.FAILED, started_minutes_ago=30, duration_minutes=5, error="timeout")
    lines = describe_state(None, finished, NOW).splitlines()
    assert len(lines) == 2
    assert lines[0] == "ACTIVE TASK: none - nothing is running right now."
    assert lines[1].startswith("LAST FINISHED TASK: ") and "Reason: timeout" in lines[1]


def test_describe_state_does_not_repeat_active_task_as_last_finished():
    running = snapshot(task_id="same-id")
    text = describe_state(running, running, NOW)
    assert "LAST FINISHED TASK" not in text
