"""The main use case: one owner message in -> one assistant reply out.

Flow:
  1. Snapshot live task state (active task + last finished task).
  2. Ask the supervisor LLM (OpenRouter -> Groq chain) for a JSON decision,
     with the state block embedded in the system prompt.
  3. Execute the decision: chat, start job search, start another task, cancel.
  4. Record the exchange in conversation history.

A lock serialises message handling so two quick messages cannot both try to
start a task at the same time. LLM calls are blocking HTTP, so they run in a
worker thread to keep the Telegram event loop responsive.
"""

from __future__ import annotations

import asyncio
import json
import logging
from datetime import datetime
from typing import Awaitable, Callable, Mapping

from kestrel.application.async_bridge import aiter_from_sync
from kestrel.application.decisions import parse_supervisor_decision
from kestrel.application.prompts import build_supervisor_system_prompt
from kestrel.application.reply_stream import StreamingReplyExtractor
from kestrel.application.status import describe_state
from kestrel.application.task_manager import TaskManager, busy_message
from kestrel.domain.clock import utc_now
from kestrel.domain.exceptions import LLMClientError
from kestrel.domain.models import ChatMessage, SupervisorAction, SupervisorDecision, TaskStatus
from kestrel.domain.ports import ConversationPort, LLMPort, SubagentPort, TaskRegistryPort

logger = logging.getLogger("kestrel.supervisor")

LLM_UNAVAILABLE_REPLY = (
    "Sorry, my supervisor model is unavailable right now. Please try again in a minute."
)


class HandleMessageUseCase:
    def __init__(
        self,
        *,
        llm: LLMPort,
        registry: TaskRegistryPort,
        tasks: TaskManager,
        conversation: ConversationPort,
        subagents: Mapping[str, SubagentPort],
        max_tokens: int = 800,
        temperature: float = 0.2,
        clock: Callable[[], datetime] = utc_now,
    ):
        self._llm = llm
        self._registry = registry
        self._tasks = tasks
        self._conversation = conversation
        self._subagents = dict(subagents)
        self._max_tokens = max_tokens
        self._temperature = temperature
        self._clock = clock
        self._lock = asyncio.Lock()

    async def execute(
        self,
        user_text: str,
        on_delta: Callable[[str], Awaitable[None]] | None = None,
    ) -> str:
        text = (user_text or "").strip()
        if not text:
            return "I can only read text messages right now."

        async with self._lock:
            now = self._clock()
            state_text = describe_state(
                self._registry.active(), self._registry.last_finished(), now
            )
            system_prompt = build_supervisor_system_prompt(
                state_text=state_text,
                subagents=[subagent.info for subagent in self._subagents.values()],
                now=now,
            )
            turns = [*self._conversation.recent(), ChatMessage(role="user", content=text)]

            try:
                if on_delta is None:
                    raw = await asyncio.to_thread(
                        self._llm.chat,
                        system_prompt,
                        turns,
                        None,
                        self._max_tokens,
                        self._temperature,
                    )
                else:
                    raw = await self._stream_raw(system_prompt, turns, on_delta)
            except LLMClientError as exc:
                logger.error("supervisor LLM failed: %s", exc)
                reply = LLM_UNAVAILABLE_REPLY
            except Exception:
                logger.exception("supervisor LLM crashed unexpectedly")
                reply = LLM_UNAVAILABLE_REPLY
            else:
                decision = parse_supervisor_decision(raw)
                logger.info("supervisor decision: %s", decision.action.value)
                reply = await self._apply_decision(decision, user_text=text)

            self._conversation.add_user(text)
            self._conversation.add_assistant(reply)
            return reply

    async def _stream_raw(
        self,
        system_prompt: str,
        turns: list[ChatMessage],
        on_delta: Callable[[str], Awaitable[None]],
    ) -> str:
        extractor = StreamingReplyExtractor()
        try:
            async for chunk in aiter_from_sync(
                lambda: self._llm.stream_chat(
                    system_prompt, turns, None, self._max_tokens, self._temperature
                )
            ):
                delta = extractor.feed(chunk)
                if delta:
                    await on_delta(delta)
        except LLMClientError:
            if not extractor.shown:
                raise  # nothing shown: normal failure path
            logger.exception("stream died after partial reply")
            return json.dumps({"action": "chat", "message": extractor.shown + " ..."})
        return extractor.raw

    # ------------------------------------------------------------------ decision handling
    async def _apply_decision(self, decision: SupervisorDecision, *, user_text: str) -> str:
        if decision.action is SupervisorAction.CHAT:
            message = decision.message.strip()
            return message or "Okay."

        if decision.action is SupervisorAction.START_JOB_SEARCH:
            active = self._registry.active()
            if active is not None:
                return busy_message(active)
            return await self._tasks.start(
                "opencode", request=decision.task.strip() or user_text
            )

        if decision.action is SupervisorAction.START_TASK:
            active = self._registry.active()
            if active is not None:
                return busy_message(active)
            subagent_name = decision.subagent.strip().lower() or "general"
            if subagent_name not in self._subagents:
                known = ", ".join(sorted(self._subagents))
                return (
                    f"I don't have a subagent called '{subagent_name}'. "
                    f"Available subagents: {known}."
                )
            request = decision.task.strip()
            if not request:
                return "What exactly should the task do? Please tell me the task."
            return await self._tasks.start(subagent_name, request=request)

        if decision.action is SupervisorAction.CANCEL_TASK:
            active = self._registry.active()
            if active is None:
                return "Nothing is running right now, so there is nothing to cancel."
            cancelled = await self._tasks.cancel(active.id)
            if cancelled is None or cancelled.status is not TaskStatus.CANCELLED:
                return (
                    f"I tried to cancel {active.title.lower()} (task {active.id}), "
                    "but it did not stop in time. It may still finish on its own."
                )
            return f"Cancelled {active.title.lower()} (task {active.id})."

        # Unreachable for known enum values, but never crash on a surprise.
        logger.warning("unhandled supervisor action: %r", decision.action)
        return "Sorry, I didn't understand what to do with that."
