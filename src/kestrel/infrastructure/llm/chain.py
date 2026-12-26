"""LLMChain: wraps an ordered list of LLMPort backends behind a single LLMPort.

Configured by SUPERVISOR_CHAIN (default "openrouter,groq"): backends are tried
left to right; on any failure the chain logs a warning and moves to the next.
When every backend fails it raises LLMClientError. A backend whose key was not
configured is simply absent from the chain (see llm_factory).
"""

from __future__ import annotations

import logging
from typing import Iterator, Mapping, Sequence

from kestrel.domain.exceptions import LLMClientError
from kestrel.domain.models import ChatMessage
from kestrel.domain.ports import LLMPort

logger = logging.getLogger("kestrel.llm.chain")


class LLMChain(LLMPort):
    def __init__(
        self,
        role: str,
        order: Sequence[str],
        backends: Mapping[str, LLMPort],
        supports_structured: Mapping[str, bool] | None = None,
    ):
        order = list(order)
        missing = [name for name in order if name not in backends]
        if missing:
            raise LLMClientError(f"LLMChain '{role}': unknown backend(s) in order: {missing}")
        if not order:
            raise LLMClientError(f"LLMChain '{role}': order is empty")

        self.role = role
        self.order = order
        self.backends = dict(backends)
        self.supports_structured = dict(supports_structured or {})
        self.last_backend_used: str | None = None

    def chat(
        self,
        system_prompt: str,
        turns: Sequence[ChatMessage],
        response_format: dict | None = None,
        max_tokens: int = 800,
        temperature: float = 0.2,
    ) -> str:
        errors: list[str] = []

        for name in self.order:
            if response_format is not None and not self.supports_structured.get(name, True):
                logger.info(
                    "[%s] skipping '%s' - doesn't support structured output", self.role, name
                )
                continue

            try:
                out = self.backends[name].chat(
                    system_prompt=system_prompt,
                    turns=turns,
                    response_format=response_format,
                    max_tokens=max_tokens,
                    temperature=temperature,
                )
                if not out or not out.strip():
                    raise LLMClientError("empty response")
                self.last_backend_used = name
                logger.info("[%s] backend '%s' succeeded", self.role, name)
                return out
            except Exception as exc:  # any backend failure falls through to the next
                errors.append(f"{name}: {exc}")
                logger.warning(
                    "[%s] backend '%s' failed - moving to next in chain: %s",
                    self.role, name, exc,
                )

        raise LLMClientError(
            f"LLMChain '{self.role}': all backends failed. Errors: {' | '.join(errors)}"
        )

    def stream_chat(
        self,
        system_prompt: str,
        turns: Sequence[ChatMessage],
        response_format: dict | None = None,
        max_tokens: int = 800,
        temperature: float = 0.2,
    ) -> Iterator[str]:
        errors: list[str] = []
        for name in self.order:
            if response_format is not None and not self.supports_structured.get(name, True):
                logger.info(
                    "[%s] skipping '%s' - doesn't support structured output", self.role, name
                )
                continue
            started = False
            try:
                for piece in self.backends[name].stream_chat(
                    system_prompt=system_prompt,
                    turns=turns,
                    response_format=response_format,
                    max_tokens=max_tokens,
                    temperature=temperature,
                ):
                    started = True
                    yield piece
                if not started:
                    raise LLMClientError("empty response")
                self.last_backend_used = name
                logger.info("[%s] backend '%s' stream succeeded", self.role, name)
                return
            except Exception as exc:
                if started:  # cannot fail over after showing text
                    raise LLMClientError(
                        f"[{self.role}] '{name}' died mid-stream: {exc}"
                    ) from exc
                errors.append(f"{name}: {exc}")
                logger.warning(
                    "[%s] backend '%s' failed before first token: %s",
                    self.role, name, exc,
                )
        raise LLMClientError(
            f"LLMChain '{self.role}': all backends failed. Errors: {' | '.join(errors)}"
        )

    def status(self) -> dict:
        """Non-secret snapshot of the chain, safe to log."""
        return {
            "role": self.role,
            "order": list(self.order),
            "last_backend_used": self.last_backend_used,
        }
