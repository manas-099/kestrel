"""Concrete LLMPort implementation for OpenRouter (primary supervisor backend).

Plain OpenAI-compatible chat completions over requests, with retries. Never
logs the API key; error messages include only status code and a short body.
"""

from __future__ import annotations

import json
import logging
import time
from typing import Iterator, Sequence

import requests

from kestrel.config.settings import OpenRouterSettings
from kestrel.domain.exceptions import LLMClientError
from kestrel.domain.models import ChatMessage
from kestrel.domain.ports import LLMPort

logger = logging.getLogger("kestrel.llm.openrouter")


class OpenRouterClient(LLMPort):
    def __init__(self, settings: OpenRouterSettings):
        self.settings = settings

    def chat(
        self,
        system_prompt: str,
        turns: Sequence[ChatMessage],
        response_format: dict | None = None,
        max_tokens: int = 800,
        temperature: float = 0.2,
    ) -> str:
        messages = [{"role": "system", "content": system_prompt}]
        messages.extend({"role": turn.role, "content": turn.content} for turn in turns)

        payload: dict = {
            "model": self.settings.MODEL_NAME,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if response_format is not None:
            payload["response_format"] = response_format

        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.settings.API_KEY}",
        }

        last_error: str | None = None
        for attempt in range(1, self.settings.MAX_RETRIES + 1):
            try:
                logger.info(
                    "Calling OpenRouter (attempt %d/%d)", attempt, self.settings.MAX_RETRIES
                )
                resp = requests.post(
                    self.settings.API_URL,
                    headers=headers,
                    json=payload,
                    timeout=self.settings.TIMEOUT_SECONDS,
                )
                if resp.status_code >= 400:
                    last_error = f"http_{resp.status_code}: {resp.text[:300]}"
                    logger.warning("OpenRouter returned error: %s", last_error)
                    if 400 <= resp.status_code < 500:
                        break  # client error (bad key/model): retrying won't help
                    if attempt < self.settings.MAX_RETRIES:
                        time.sleep(self.settings.RETRY_DELAY_SECONDS)
                    continue

                result = resp.json()
                content = result["choices"][0]["message"]["content"]
                if not content or not content.strip():
                    last_error = "empty_content"
                    logger.warning("OpenRouter returned empty content")
                    if attempt < self.settings.MAX_RETRIES:
                        time.sleep(self.settings.RETRY_DELAY_SECONDS)
                    continue
                return content

            except requests.exceptions.RequestException as exc:
                last_error = f"request_failed: {exc}"
                logger.warning("%s", last_error)
                if attempt < self.settings.MAX_RETRIES:
                    time.sleep(self.settings.RETRY_DELAY_SECONDS)
            except (KeyError, IndexError, TypeError, ValueError) as exc:
                last_error = f"unexpected_response_shape: {exc}"
                logger.error("%s", last_error)
                if attempt < self.settings.MAX_RETRIES:
                    time.sleep(self.settings.RETRY_DELAY_SECONDS)

        logger.error(
            "OpenRouterClient giving up after %d attempts: %s",
            self.settings.MAX_RETRIES, last_error,
        )
        raise LLMClientError(f"OpenRouterClient giving up: {last_error}")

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

        payload: dict = {
            "model": self.settings.MODEL_NAME,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "stream": True,
        }
        if response_format is not None:
            payload["response_format"] = response_format

        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.settings.API_KEY}",
        }

        last_error: str | None = None
        for attempt in range(1, self.settings.MAX_RETRIES + 1):
            yielded = False
            try:
                logger.info(
                    "Streaming OpenRouter (attempt %d/%d)", attempt, self.settings.MAX_RETRIES
                )
                with requests.post(
                    self.settings.API_URL,
                    headers=headers,
                    json=payload,
                    timeout=self.settings.TIMEOUT_SECONDS,
                    stream=True,
                ) as resp:
                    if resp.status_code >= 400:
                        last_error = f"http_{resp.status_code}: {resp.text[:300]}"
                        logger.warning("OpenRouter returned error: %s", last_error)
                        if 400 <= resp.status_code < 500:
                            break  # client error (bad key/model): retrying won't help
                        if attempt < self.settings.MAX_RETRIES:
                            time.sleep(self.settings.RETRY_DELAY_SECONDS)
                        continue

                    resp.encoding = "utf-8"
                    for line in resp.iter_lines(decode_unicode=True):
                        if not line or line.startswith(":") or not line.startswith("data:"):
                            continue
                        data = line[5:].strip()
                        if data == "[DONE]":
                            break
                        chunk = json.loads(data)
                        if "error" in chunk:
                            raise LLMClientError(f"stream error: {str(chunk['error'])[:200]}")
                        choices = chunk.get("choices") or [{}]
                        piece = (choices[0].get("delta") or {}).get("content")
                        if piece:
                            yielded = True
                            yield piece

                if yielded:
                    return
                last_error = "empty_stream"
                logger.warning("OpenRouter returned empty stream")
            except (requests.exceptions.RequestException, ValueError, LLMClientError) as exc:
                if yielded:  # text already shown: no retry
                    raise LLMClientError(f"stream interrupted: {exc}") from exc
                last_error = f"stream_failed: {exc}"
                logger.warning("%s", last_error)

            if attempt < self.settings.MAX_RETRIES:
                time.sleep(self.settings.RETRY_DELAY_SECONDS)

        logger.error(
            "OpenRouterClient stream giving up after %d attempts: %s",
            self.settings.MAX_RETRIES, last_error,
        )
        raise LLMClientError(f"OpenRouterClient giving up: {last_error}")
