"""Task models: the live state of a background worker task.

A TaskSnapshot is the only thing the supervisor sees about a task. It is
immutable - every state change goes through the TaskRegistry, which replaces
the stored snapshot and keeps the latest finished one for context.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from enum import Enum


class TaskStatus(str, Enum):
    RUNNING = "running"
    SUCCEEDED = "succeeded"
    FAILED = "failed"
    CANCELLED = "cancelled"

    @property
    def is_terminal(self) -> bool:
        return self is not TaskStatus.RUNNING


@dataclass(frozen=True)
class TaskSnapshot:
    id: str
    subagent: str
    title: str
    request: str
    status: TaskStatus
    phase: str
    started_at: datetime
    expected_min_seconds: int
    expected_max_seconds: int
    finished_at: datetime | None = None
    result: str | None = None
    error: str | None = None
    log_path: str | None = None
