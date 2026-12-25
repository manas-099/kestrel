"""Outbound chat channel contract (implemented by the Telegram adapter in
infrastructure; the application layer only ever calls `send`)."""

from __future__ import annotations

from abc import ABC, abstractmethod


class ChatTransportPort(ABC):
    @abstractmethod
    async def send(self, text: str) -> None:
        """Deliver a plain-text message to the owner. Must not raise on
        transient network trouble - implementations retry and log."""
        raise NotImplementedError
