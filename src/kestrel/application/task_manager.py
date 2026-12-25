"""Task lifecycle orchestration: start a subagent in the background, keep the
registry up to date, notify the owner when it finishes, and support cancel."""

from __future__ import annotations

import asyncio
import logging
from datetime import datetime
from typing import Callable, Mapping

from kestrel.application.status import format_range
from kestrel.domain.clock import utc_now
from kestrel.domain.models import TaskSnapshot, TaskStatus
from kestrel.domain.ports import ChatTransportPort, SubagentPort, TaskRegistryPort

logger = logging.getLogger("kestrel.tasks")


def busy_message(snapshot: TaskSnapshot) -> str:
    return (
        f"{snapshot.title} is already running (task {snapshot.id}). "
        "Ask me what it's doing for a status update, or tell me to cancel it first."
    )


class TaskManager:
    def __init__(
        self,
        *,
        registry: TaskRegistryPort,
        subagents: Mapping[str, SubagentPort],
        notifier: ChatTransportPort,
        id_factory: Callable[[], str] | None = None,
    ):
        self._registry = registry
        self._subagents = dict(subagents)
        self._notifier = notifier
        self._id_factory = id_factory
        self._running: dict[str, asyncio.Task[None]] = {}

    # ------------------------------------------------------------------ queries
    @property
    def subagents(self) -> Mapping[str, SubagentPort]:
        return self._subagents

    # ------------------------------------------------------------------ actions
    async def start(self, subagent_name: str, request: str) -> str:
        """Start a subagent in the background and return the reply for the owner."""
        subagent = self._subagents.get(subagent_name)
        if subagent is None:
            known = ", ".join(sorted(self._subagents)) or "none"
            return f"I don't have a subagent called '{subagent_name}'. Available: {known}."

        active = self._registry.active()
        if active is not None:
            return busy_message(active)

        problem = subagent.validate()
        if problem:
            logger.warning("subagent '%s' refused to start: %s", subagent_name, problem)
            return f"I can't start {subagent.info.title.lower()} right now: {problem}"

        info = subagent.info
        task_id = self._new_task_id()
        snapshot = self._registry.create(
            task_id=task_id,
            subagent=info.name,
            title=info.title,
            request=request,
            phase="queued",
            expected_min_seconds=info.expected_min_seconds,
            expected_max_seconds=info.expected_max_seconds,
        )
        background = asyncio.create_task(
            self._run_task(snapshot.id, subagent, request),
            name=f"kestrel-task-{snapshot.id}",
        )
        self._running[snapshot.id] = background
        background.add_done_callback(lambda _t, tid=snapshot.id: self._running.pop(tid, None))

        logger.info(
            "task %s started on subagent '%s' (request: %.120s)",
            snapshot.id, info.name, request,
        )
        eta = format_range(info.expected_min_seconds, info.expected_max_seconds)
        return (
            f"Started {info.title.lower()} (task {snapshot.id}). "
            f"Typical duration: {eta}. I'll message you here when it's done. "
            "Ask me anytime what it's doing or how long it will take."
        )

    async def cancel(self, task_id: str) -> TaskSnapshot | None:
        """Cancel a running task and wait (bounded) for its cleanup."""
        snapshot = self._registry.get(task_id)
        if snapshot is None or snapshot.status is not TaskStatus.RUNNING:
            return None

        background = self._running.get(task_id)
        if background is not None and not background.done():
            background.cancel()
            try:
                await asyncio.wait_for(
                    asyncio.gather(background, return_exceptions=True), timeout=20
                )
            except asyncio.TimeoutError:
                logger.warning("task %s did not stop within 20s of cancellation", task_id)

        current = self._registry.get(task_id)
        if current is not None and current.status is TaskStatus.RUNNING:
            # Coroutine was cancelled before it ever started, or cleanup timed out.
            current = self._registry.mark_cancelled(task_id)
        return current

    async def shutdown(self) -> None:
        """Stop every running task (called from the Telegram shutdown hook)."""
        pending = [task for task in self._running.values() if not task.done()]
        if not pending:
            return
        logger.info("stopping %d running task(s) for shutdown", len(pending))
        for task in pending:
            task.cancel()
        try:
            await asyncio.wait_for(asyncio.gather(*pending, return_exceptions=True), timeout=15)
        except asyncio.TimeoutError:
            logger.warning("some tasks did not stop within 15s of shutdown")
        for task_id in list(self._running):
            snapshot = self._registry.get(task_id)
            if snapshot is not None and snapshot.status is TaskStatus.RUNNING:
                self._registry.mark_cancelled(task_id)

    # ------------------------------------------------------------------ internals
    def _new_task_id(self) -> str:
        if self._id_factory is not None:
            base = self._id_factory()
        else:
            base = datetime.now().strftime("%Y%m%d-%H%M%S")
        if self._registry.get(base) is None:
            return base
        suffix = 2
        while self._registry.get(f"{base}-{suffix}") is not None:
            suffix += 1
        return f"{base}-{suffix}"

    async def _run_task(self, task_id: str, subagent: SubagentPort, request: str) -> None:
        def report(phase: str) -> None:
            logger.info("[task %s] phase: %s", task_id, phase)
            self._registry.update_progress(task_id, phase)

        try:
            outcome = await subagent.run(task_id, request, report)
        except asyncio.CancelledError:
            logger.info("task %s cancelled", task_id)
            self._registry.mark_cancelled(task_id)
            raise
        except Exception as exc:  # subagent must not crash the bot
            logger.exception("task %s crashed in subagent '%s'", task_id, subagent.info.name)
            self._registry.mark_failed(task_id, f"unexpected error: {exc}")
        else:
            if outcome.ok:
                self._registry.mark_succeeded(task_id, outcome.result or "Done.")
            else:
                self._registry.mark_failed(task_id, outcome.error or "the subagent failed without a reason")

        snapshot = self._registry.get(task_id)
        if snapshot is None or snapshot.status is TaskStatus.RUNNING:
            return
        if snapshot.status is TaskStatus.CANCELLED:
            return  # the cancel reply already told the owner
        if snapshot.status is TaskStatus.SUCCEEDED:
            text = snapshot.result or "Done."
        else:
            text = f"{snapshot.title} failed: {snapshot.error}"
        try:
            await self._notifier.send(text)
        except Exception:  # notifier should never raise, but never kill the loop
            logger.exception("could not deliver finish notification for task %s", task_id)
