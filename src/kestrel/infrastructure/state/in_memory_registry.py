"""In-memory TaskRegistryPort implementation.

State lives only for the lifetime of the process - good enough for a single
long-polling Telegram bot. Swap for SQLite/Redis by implementing the same port.
"""

from __future__ import annotations

import threading
from dataclasses import replace
from typing import Callable

from kestrel.domain.clock import utc_now
from kestrel.domain.models import TaskSnapshot, TaskStatus
from kestrel.domain.ports import TaskRegistryPort


class InMemoryTaskRegistry(TaskRegistryPort):
    def __init__(self, clock: Callable = utc_now):
        self._clock = clock
        self._lock = threading.RLock()
        self._tasks: dict[str, TaskSnapshot] = {}
        self._finished_order: list[str] = []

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
        with self._lock:
            if task_id in self._tasks:
                raise ValueError(f"task id already exists: {task_id}")
            snapshot = TaskSnapshot(
                id=task_id,
                subagent=subagent,
                title=title,
                request=request,
                status=TaskStatus.RUNNING,
                phase=phase,
                started_at=self._clock(),
                expected_min_seconds=expected_min_seconds,
                expected_max_seconds=expected_max_seconds,
                log_path=log_path,
            )
            self._tasks[task_id] = snapshot
            return snapshot

    def update_progress(self, task_id: str, phase: str) -> None:
        with self._lock:
            current = self._get_locked(task_id)
            if current.status is not TaskStatus.RUNNING:
                return
            if current.phase == phase:
                return
            self._tasks[task_id] = replace(current, phase=phase)

    def mark_succeeded(self, task_id: str, result: str) -> TaskSnapshot:
        return self._finish(task_id, TaskStatus.SUCCEEDED, result=result)

    def mark_failed(self, task_id: str, error: str) -> TaskSnapshot:
        return self._finish(task_id, TaskStatus.FAILED, error=error)

    def mark_cancelled(self, task_id: str) -> TaskSnapshot:
        return self._finish(task_id, TaskStatus.CANCELLED)

    def get(self, task_id: str) -> TaskSnapshot | None:
        with self._lock:
            return self._tasks.get(task_id)

    def active(self) -> TaskSnapshot | None:
        with self._lock:
            for snapshot in self._tasks.values():
                if snapshot.status is TaskStatus.RUNNING:
                    return snapshot
            return None

    def last_finished(self) -> TaskSnapshot | None:
        with self._lock:
            if not self._finished_order:
                return None
            return self._tasks.get(self._finished_order[-1])

    # ------------------------------------------------------------------ helpers
    def _get_locked(self, task_id: str) -> TaskSnapshot:
        snapshot = self._tasks.get(task_id)
        if snapshot is None:
            raise KeyError(f"unknown task id: {task_id}")
        return snapshot

    def _finish(
        self,
        task_id: str,
        status: TaskStatus,
        *,
        result: str | None = None,
        error: str | None = None,
    ) -> TaskSnapshot:
        with self._lock:
            current = self._get_locked(task_id)
            if current.status is not TaskStatus.RUNNING:
                return current  # idempotent: first terminal state wins
            finished = replace(
                current,
                status=status,
                finished_at=self._clock(),
                result=result if result is not None else current.result,
                error=error if error is not None else current.error,
            )
            self._tasks[task_id] = finished
            self._finished_order.append(task_id)
            return finished
