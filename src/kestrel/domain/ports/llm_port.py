"""Abstract contract every LLM backend must fulfil.

The application layer depends ONLY on this interface, never on a concrete
client - that is what lets OpenRouter, Groq or any future backend be swapped
(or chained) without touching a use case.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Sequence

from kestrel.domain.models import ChatMessage


class LLMPort(ABC):
    @abstractmethod
    def chat(
        self,
        system_prompt: str,
        turns: Sequence[ChatMessage],
        response_format: dict | None = None,
        max_tokens: int = 800,
        temperature: float = 0.2,
    ) -> str:
        """Return the model's text reply.

        `turns` is the conversation history oldest-first, ending with the
        user's newest message. Implementations own their retry logic and must
        raise LLMClientError when they finally give up.
        """
        raise NotImplementedError
