"""Task-state store contract. Adapter in infrastructure/state (in-memory for
now; swap for SQLite/Redis later without touching use cases)."""

from __future__ import annotations

from abc import ABC, abstractmethod

from kestrel.domain.models import TaskSnapshot


class TaskRegistryPort(ABC):
    @abstractmethod
    def create(
        self,
        *,
        task_id: str,
        subagent: str,
        title: str,
        request: str,
        phase: str,
        expected_min_seconds: int,
        expected_max_seconds: int,
        log_path: str | None = None,
    ) -> TaskSnapshot:
        """Store a new RUNNING task and return its snapshot."""
        raise NotImplementedError

    @abstractmethod
    def update_progress(self, task_id: str, phase: str) -> None:
        """Update the phase of a RUNNING task (no-op once terminal)."""
        raise NotImplementedError

    @abstractmethod
    def mark_succeeded(self, task_id: str, result: str) -> TaskSnapshot:
        raise NotImplementedError

    @abstractmethod
    def mark_failed(self, task_id: str, error: str) -> TaskSnapshot:
        raise NotImplementedError

    @abstractmethod
    def mark_cancelled(self, task_id: str) -> TaskSnapshot:
        raise NotImplementedError

    @abstractmethod
    def get(self, task_id: str) -> TaskSnapshot | None:
        raise NotImplementedError

    @abstractmethod
    def active(self) -> TaskSnapshot | None:
        """The task currently RUNNING, if any."""
        raise NotImplementedError

    @abstractmethod
    def last_finished(self) -> TaskSnapshot | None:
        """Most recently finished (succeeded/failed/cancelled) task, if any."""
        raise NotImplementedError
