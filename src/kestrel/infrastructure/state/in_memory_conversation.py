"""In-memory ConversationPort implementation (bounded recent history)."""

from __future__ import annotations

from collections import deque

from kestrel.domain.models import ChatMessage
from kestrel.domain.ports import ConversationPort


class InMemoryConversation(ConversationPort):
    def __init__(self, max_turns: int = 12):
        self._max_messages = max(1, int(max_turns)) * 2
        self._messages: deque[ChatMessage] = deque(maxlen=self._max_messages)

    def add_user(self, text: str) -> None:
        self._messages.append(ChatMessage(role="user", content=text))

    def add_assistant(self, text: str) -> None:
        self._messages.append(ChatMessage(role="assistant", content=text))

    def recent(self) -> list[ChatMessage]:
        return list(self._messages)

    def clear(self) -> None:
        self._messages.clear()
