"""Groq-backed LLM clients (fallback supervisor backend).

GroqFallbackClient wraps a primary + fallback model pair: retries the primary
on failure/rate limit, then switches to the fallback model for that call.
"""

from __future__ import annotations

import copy
import logging
import time
from typing import Iterator, Sequence

from groq import APIStatusError, Groq, RateLimitError

from kestrel.config.settings import GroqSettings
from kestrel.domain.exceptions import LLMClientError
from kestrel.domain.models import ChatMessage
from kestrel.domain.ports import LLMPort

logger = logging.getLogger("kestrel.llm.groq")


class GroqLLMClient(LLMPort):
    """Wraps Groq's API for a single named model."""

    def __init__(self, api_key: str, model: str, timeout: int):
        self.model = model
        self.timeout = timeout
        self.client = Groq(api_key=api_key)

    def chat(
        self,
        system_prompt: str,
        turns: Sequence[ChatMessage],
        response_format: dict | None = None,
        max_tokens: int = 800,
        temperature: float = 0.2,
    ) -> str:
        try:
            messages = [{"role": "system", "content": system_prompt}]
            messages.extend({"role": turn.role, "content": turn.content} for turn in turns)

            kwargs: dict = dict(
                model=self.model,
                messages=messages,
                max_tokens=max_tokens,
                temperature=temperature,
                timeout=self.timeout,
            )
            # gpt-oss (reasoning model) burns tokens on internal "thinking";
            # keep that minimal since the supervisor only needs a small JSON decision.
            if "gpt-oss" in self.model:
                kwargs["reasoning_effort"] = "low"
            if response_format is not None:
                kwargs["response_format"] = _ensure_strict_schema(response_format)

            response = self.client.chat.completions.create(**kwargs)
            content = response.choices[0].message.content

            if not content or not content.strip():
                finish_reason = response.choices[0].finish_reason
                logger.error(
                    "Empty content from model=%s, finish_reason=%s", self.model, finish_reason
                )
                raise LLMClientError(f"Empty content (finish_reason={finish_reason})")
            return content

        except (RateLimitError, APIStatusError, LLMClientError):
            raise
        except Exception as exc:
            logger.error("Unexpected error calling model=%s: %s", self.model, exc)
            raise

    def stream_chat(
        self,
        system_prompt: str,
        turns: Sequence[ChatMessage],
        response_format: dict | None = None,
        max_tokens: int = 800,
        temperature: float = 0.2,
    ) -> Iterator[str]:
        messages = [{"role": "system", "content": system_prompt}]
        messages.extend({"role": turn.role, "content": turn.content} for turn in turns)

        kwargs: dict = dict(
            model=self.model,
            messages=messages,
            max_tokens=max_tokens,
            temperature=temperature,
            timeout=self.timeout,
            stream=True,
        )
        if "gpt-oss" in self.model:
            kwargs["reasoning_effort"] = "low"
        if response_format is not None:
            kwargs["response_format"] = _ensure_strict_schema(response_format)

        got_any = False
        for chunk in self.client.chat.completions.create(**kwargs):
            if not chunk.choices:
                continue
            piece = chunk.choices[0].delta.content
            if piece:
                got_any = True
                yield piece
        if not got_any:
            raise LLMClientError("Empty content from stream")


def _ensure_strict_schema(response_format: dict) -> dict:
    """Groq strict json_schema requires additionalProperties: false on every object."""
    out = copy.deepcopy(response_format)

    def _walk(node):
        if isinstance(node, dict):
            if node.get("type") == "object":
                node.setdefault("additionalProperties", False)
                properties = node.get("properties")
                if isinstance(properties, dict):
                    node["required"] = list(properties.keys())
            for value in node.values():
                _walk(value)
        elif isinstance(node, list):
            for item in node:
                _walk(item)

    _walk(out)
    return out


class GroqFallbackClient(LLMPort):
    """Retries the primary model; on repeated failure switches to the fallback."""

    def __init__(self, settings: GroqSettings):
        self.settings = settings
        self.primary = GroqLLMClient(
            settings.API_KEY, settings.PRIMARY_MODEL, settings.TIMEOUT_SECONDS
        )
        self.fallback = GroqLLMClient(
            settings.API_KEY, settings.FALLBACK_MODEL, settings.TIMEOUT_SECONDS
        )

    def chat(
        self,
        system_prompt: str,
        turns: Sequence[ChatMessage],
        response_format: dict | None = None,
        max_tokens: int = 800,
        temperature: float = 0.2,
    ) -> str:
        last_error: str | None = None

        for attempt in range(1, self.settings.MAX_RETRIES_PER_MODEL + 1):
            try:
                logger.info(
                    "Primary model attempt %d/%d",
                    attempt, self.settings.MAX_RETRIES_PER_MODEL,
                )
                return self.primary.chat(
                    system_prompt, turns, response_format, max_tokens, temperature
                )
            except RateLimitError as exc:
                last_error = f"rate_limit: {exc}"
                logger.warning("Primary rate-limited (attempt %d)", attempt)
                if attempt < self.settings.MAX_RETRIES_PER_MODEL:
                    time.sleep(self.settings.RETRY_DELAY_SECONDS)
            except Exception as exc:
                last_error = f"error: {exc}"
                logger.warning("Primary failed (attempt %d): %s", attempt, exc)
                if attempt < self.settings.MAX_RETRIES_PER_MODEL:
                    time.sleep(self.settings.RETRY_DELAY_SECONDS)

        logger.warning(
            "Primary exhausted (last_error=%s) - switching to fallback model %s",
            last_error, self.settings.FALLBACK_MODEL,
        )
        try:
            return self.fallback.chat(
                system_prompt, turns, response_format, max_tokens, temperature
            )
        except Exception as exc:
            raise LLMClientError(
                f"Both primary ({self.settings.PRIMARY_MODEL}) and "
                f"fallback ({self.settings.FALLBACK_MODEL}) failed. "
                f"Primary: {last_error}. Fallback: {exc}"
            )

    def stream_chat(
        self,
        system_prompt: str,
        turns: Sequence[ChatMessage],
        response_format: dict | None = None,
        max_tokens: int = 800,
        temperature: float = 0.2,
    ) -> Iterator[str]:
        last_error: str | None = None

        for attempt in range(1, self.settings.MAX_RETRIES_PER_MODEL + 1):
            started = False
            try:
                logger.info(
                    "Primary model stream attempt %d/%d",
                    attempt, self.settings.MAX_RETRIES_PER_MODEL,
                )
                for piece in self.primary.stream_chat(
                    system_prompt, turns, response_format, max_tokens, temperature
                ):
                    started = True
                    yield piece
                return
            except RateLimitError as exc:
                if started:
                    raise LLMClientError(f"Primary died mid-stream: {exc}") from exc
                last_error = f"rate_limit: {exc}"
                logger.warning("Primary stream rate-limited (attempt %d)", attempt)
                if attempt < self.settings.MAX_RETRIES_PER_MODEL:
                    time.sleep(self.settings.RETRY_DELAY_SECONDS)
            except Exception as exc:
                if started:
                    raise LLMClientError(f"Primary died mid-stream: {exc}") from exc
                last_error = f"error: {exc}"
                logger.warning("Primary stream failed (attempt %d): %s", attempt, exc)
                if attempt < self.settings.MAX_RETRIES_PER_MODEL:
                    time.sleep(self.settings.RETRY_DELAY_SECONDS)

        logger.warning(
            "Primary stream exhausted (last_error=%s) - switching to fallback model %s",
            last_error, self.settings.FALLBACK_MODEL,
        )
        started = False
        try:
            for piece in self.fallback.stream_chat(
                system_prompt, turns, response_format, max_tokens, temperature
            ):
                started = True
                yield piece
        except Exception as exc:
            if started:
                raise LLMClientError(f"Fallback died mid-stream: {exc}") from exc
            raise LLMClientError(
                f"Both primary ({self.settings.PRIMARY_MODEL}) and "
                f"fallback ({self.settings.FALLBACK_MODEL}) failed. "
                f"Primary: {last_error}. Fallback: {exc}"
            )
