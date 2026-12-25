"""Worker-subagent contract.

A subagent is anything the supervisor can hand a task to. It reports coarse
human-readable progress phases while running (so the owner can ask "what are
you doing?" mid-run) and returns one outcome. Adding a new worker means
writing one adapter for this port and registering it in main.py.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Protocol


@dataclass(frozen=True)
class SubagentInfo:
    name: str                   # short id used in decisions, e.g. "opencode"
    title: str                  # human title, e.g. "Job search"
    description: str            # shown to the supervisor LLM
    expected_min_seconds: int   # typical duration range
    expected_max_seconds: int


@dataclass(frozen=True)
class SubagentOutcome:
    ok: bool
    result: str | None = None   # user-facing text on success (e.g. "Done. ... link")
    error: str | None = None    # user-facing failure reason


class ProgressCallback(Protocol):
    """Called by the subagent whenever its phase changes (thread/loop safe
    from the caller's point of view: it just updates the task registry)."""

    def __call__(self, phase: str) -> None: ...


class SubagentPort(ABC):
    @property
    @abstractmethod
    def info(self) -> SubagentInfo:
        raise NotImplementedError

    @abstractmethod
    def validate(self) -> str | None:
        """Return a user-facing problem string if the subagent cannot run
        right now (missing prompt, missing binary...), else None."""
        raise NotImplementedError

    @abstractmethod
    async def run(self, task_id: str, request: str, report: ProgressCallback) -> SubagentOutcome:
        """Run the task to completion. Must clean up child processes when
        cancelled (asyncio.CancelledError) and let cancellation propagate."""
        raise NotImplementedError
