"""Shared fakes and helpers for unit and integration tests.

These implement the domain ports directly so tests exercise the real
application use cases and state adapters without any network, subprocess or
Telegram access.
"""

from __future__ import annotations

import asyncio
import time
from typing import Awaitable, Callable, Iterable, Sequence

from kestrel.domain.exceptions import LLMClientError
from kestrel.domain.models import ChatMessage
from kestrel.domain.ports import (
    ChatTransportPort,
    LLMPort,
    ProgressCallback,
    SubagentInfo,
    SubagentOutcome,
    SubagentPort,
)


# --------------------------------------------------------------------------- #
# LLM                                                                          #
# --------------------------------------------------------------------------- #
class FakeLLM(LLMPort):
    """Scripted LLMPort: pops replies in order; an Exception instance is raised."""

    def __init__(
        self,
        replies: Iterable[str | BaseException] = (),
        *,
        error: BaseException | None = None,
        backend_name: str = "fake",
        chunk_size: int | None = None,
        fail_after_chunks: int | None = None,
    ):
        self.replies = list(replies)
        self.error = error
        self.backend_name = backend_name
        self.chunk_size = chunk_size
        self.fail_after_chunks = fail_after_chunks
        self.calls: list[dict] = []

    def chat(
        self,
        system_prompt: str,
        turns: Sequence[ChatMessage],
        response_format: dict | None = None,
        max_tokens: int = 800,
        temperature: float = 0.2,
    ) -> str:
        self.calls.append(
            {
                "system_prompt": system_prompt,
                "turns": list(turns),
                "response_format": response_format,
                "max_tokens": max_tokens,
                "temperature": temperature,
            }
        )
        if self.error is not None:
            raise self.error
        if not self.replies:
            raise AssertionError(f"{self.backend_name}: no scripted replies left")
        reply = self.replies.pop(0)
        if isinstance(reply, BaseException):
            raise reply
        return reply

    def stream_chat(
        self,
        system_prompt: str,
        turns: Sequence[ChatMessage],
        response_format: dict | None = None,
        max_tokens: int = 800,
        temperature: float = 0.2,
    ):
        reply = self.chat(system_prompt, turns, response_format, max_tokens, temperature)
        size = self.chunk_size or len(reply) or 1
        for count, start in enumerate(range(0, len(reply), size)):
            if self.fail_after_chunks is not None and count >= self.fail_after_chunks:
                raise LLMClientError("stream died")
            yield reply[start:start + size]


# --------------------------------------------------------------------------- #
# Chat transport                                                               #
# --------------------------------------------------------------------------- #
class RecordingNotifier(ChatTransportPort):
    """Captures every message a task sends when it finishes."""

    def __init__(self, *, fail: bool = False):
        self.messages: list[str] = []
        self.fail = fail

    async def send(self, text: str) -> None:
        if self.fail:
            raise RuntimeError("notifier down")
        self.messages.append(text)


# --------------------------------------------------------------------------- #
# Subagents                                                                    #
# --------------------------------------------------------------------------- #
Behavior = Callable[[str, str, ProgressCallback], Awaitable[SubagentOutcome]]


class FakeSubagent(SubagentPort):
    """Configurable worker. `behavior(task_id, request, report)` drives the run."""

    def __init__(
        self,
        name: str = "general",
        title: str = "General task",
        *,
        description: str | None = None,
        problem: str | None = None,
        behavior: Behavior | None = None,
        min_seconds: int = 10,
        max_seconds: int = 60,
    ):
        self._info = SubagentInfo(
            name=name,
            title=title,
            description=description or f"fake {name} subagent",
            expected_min_seconds=min_seconds,
            expected_max_seconds=max_seconds,
        )
        self._problem = problem
        self._behavior = behavior
        self.runs: list[tuple[str, str]] = []
        self.phase_log: list[str] = []

    @property
    def info(self) -> SubagentInfo:
        return self._info

    def validate(self) -> str | None:
        return self._problem

    async def run(self, task_id: str, request: str, report: ProgressCallback) -> SubagentOutcome:
        self.runs.append((task_id, request))

        def tracking_report(phase: str) -> None:
            self.phase_log.append(phase)
            report(phase)

        if self._behavior is not None:
            return await self._behavior(task_id, request, tracking_report)
        tracking_report("working")
        return SubagentOutcome(ok=True, result=f"Done: {request}")


def ok_after(
    phases: Sequence[str] = (),
    *,
    result: str = "Done.",
    wait: asyncio.Event | None = None,
) -> Behavior:
    """Behavior factory: report phases, optionally wait on a gate, then succeed."""

    async def behavior(task_id: str, request: str, report: ProgressCallback) -> SubagentOutcome:
        for phase in phases:
            report(phase)
        if wait is not None:
            await wait.wait()
        return SubagentOutcome(ok=True, result=result)

    return behavior


def fail_after(
    phases: Sequence[str] = (),
    *,
    error: str = "boom",
    wait: asyncio.Event | None = None,
) -> Behavior:
    """Behavior factory: report phases, optionally wait on a gate, then fail."""

    async def behavior(task_id: str, request: str, report: ProgressCallback) -> SubagentOutcome:
        for phase in phases:
            report(phase)
        if wait is not None:
            await wait.wait()
        return SubagentOutcome(ok=False, error=error)

    return behavior


# --------------------------------------------------------------------------- #
# Async helpers                                                                #
# --------------------------------------------------------------------------- #
async def wait_until(
    predicate: Callable[[], bool],
    *,
    timeout: float = 3.0,
    interval: float = 0.01,
) -> None:
    """Poll until predicate() is truthy, or fail the test after `timeout` seconds."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return
        await asyncio.sleep(interval)
    raise AssertionError(f"condition not met within {timeout}s")
