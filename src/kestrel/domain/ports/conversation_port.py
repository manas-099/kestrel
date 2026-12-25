"""Conversation-history contract (recent turns between owner and supervisor)."""

from __future__ import annotations

from abc import ABC, abstractmethod

from kestrel.domain.models import ChatMessage


class ConversationPort(ABC):
    @abstractmethod
    def add_user(self, text: str) -> None: ...

    @abstractmethod
    def add_assistant(self, text: str) -> None: ...

    @abstractmethod
    def recent(self) -> list[ChatMessage]:
        """Oldest to newest. Already capped to the configured history length."""
        raise NotImplementedError

    @abstractmethod
    def clear(self) -> None: ...
