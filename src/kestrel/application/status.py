"""Human-readable descriptions of live task state.

These strings are what the supervisor LLM reads to answer questions like
"what are you doing?" and "how long will it take?". Formatting lives in code
so the model only phrases the answer and can never invent progress.
"""

from __future__ import annotations

from datetime import datetime

from kestrel.domain.models import TaskSnapshot, TaskStatus


def format_duration(seconds: float) -> str:
    seconds = max(0, int(round(seconds)))
    if seconds < 60:
        return f"{seconds} sec"
    minutes = seconds // 60
    if minutes < 60:
        return f"{minutes} min"
    hours, rem = divmod(minutes, 60)
    return f"{hours} h {rem:02d} min"


def format_range(min_seconds: int, max_seconds: int) -> str:
    lo, hi = sorted((int(min_seconds), int(max_seconds)))
    if lo >= 60 and lo % 60 == 0 and hi % 60 == 0:
        return f"{lo // 60} to {hi // 60} min"
    return f"{format_duration(lo)} to {format_duration(hi)}"


def describe_task(snapshot: TaskSnapshot, now: datetime) -> str:
    who = f"{snapshot.title} (task {snapshot.id}, subagent '{snapshot.subagent}')"

    if snapshot.status is TaskStatus.RUNNING:
        elapsed = max(0.0, (now - snapshot.started_at).total_seconds())
        parts = [
            f"{who} is running for {format_duration(elapsed)}.",
            f"Current phase: {snapshot.phase}.",
            f"Typical total duration: {format_range(snapshot.expected_min_seconds, snapshot.expected_max_seconds)}.",
        ]
        if elapsed > snapshot.expected_max_seconds:
            parts.append("It has been running longer than the typical range and may finish soon.")
        return " ".join(parts)

    finished_at = snapshot.finished_at or now
    duration = format_duration(max(0.0, (finished_at - snapshot.started_at).total_seconds()))

    if snapshot.status is TaskStatus.SUCCEEDED:
        return f"{who} finished successfully in {duration}. Result: {snapshot.result or 'done (no text result)'}"
    if snapshot.status is TaskStatus.FAILED:
        return f"{who} failed after {duration}. Reason: {snapshot.error or 'unknown error'}"
    return f"{who} was cancelled after {duration}."


def describe_state(
    active: TaskSnapshot | None,
    last_finished: TaskSnapshot | None,
    now: datetime,
) -> str:
    lines: list[str] = []
    if active is not None:
        lines.append("ACTIVE TASK: " + describe_task(active, now))
    else:
        lines.append("ACTIVE TASK: none - nothing is running right now.")
    if last_finished is not None and (active is None or last_finished.id != active.id):
        lines.append("LAST FINISHED TASK: " + describe_task(last_finished, now))
    return "\n".join(lines)
