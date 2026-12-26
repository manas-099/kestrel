"""Progressive Telegram message sender with throttling and safe fallbacks."""
from __future__ import annotations

import time
from typing import Awaitable, Callable

from telegram.error import BadRequest, RetryAfter, TelegramError

from kestrel.infrastructure.telegram.transport import split_message


class TelegramReplyStream:
    CURSOR = " \u258c"

    def __init__(
        self,
        bot,
        chat_id: int,
        send_text: Callable[[str], Awaitable[object]],
        *,
        min_interval: float = 1.0,
        min_chars: int = 20,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._bot = bot
        self._chat_id = chat_id
        self._send_text = send_text
        self._min_interval = min_interval
        self._min_chars = min_chars
        self._clock = clock
        self._text = ""            # everything received so far
        self._shown = ""           # what the Telegram message currently contains (no cursor)
        self._message_id: int | None = None
        self._last_edit = 0.0
        self._blocked_until = 0.0
        self._broken = False

    async def push(self, delta: str) -> None:
        self._text += delta
        if self._broken:
            return
        now = self._clock()
        visible = self._text[:4000]
        try:
            if self._message_id is None:
                msg = await self._bot.send_message(
                    chat_id=self._chat_id, text=visible + self.CURSOR
                )
                self._message_id, self._shown, self._last_edit = msg.message_id, visible, now
            elif (
                now >= self._blocked_until
                and now - self._last_edit >= self._min_interval
                and len(visible) - len(self._shown) >= self._min_chars
            ):
                await self._edit(visible + self.CURSOR)
                self._shown, self._last_edit = visible, now
        except RetryAfter as exc:
            self._blocked_until = now + float(exc.retry_after)
        except BadRequest as exc:
            if "not modified" not in str(exc).lower():
                self._broken = True
        except TelegramError:
            self._broken = True

    async def finish(self, final_text: str) -> None:
        chunks = split_message(final_text)
        if self._message_id is None or self._broken:
            for chunk in chunks:
                await self._send_text(chunk)
            return
        try:
            await self._edit(chunks[0])
        except RetryAfter:
            for chunk in chunks:
                await self._send_text(chunk)
            return
        except BadRequest as exc:
            if "not modified" not in str(exc).lower():
                for chunk in chunks:
                    await self._send_text(chunk)
                return
        except TelegramError:
            for chunk in chunks:
                await self._send_text(chunk)
            return
        for chunk in chunks[1:]:
            await self._send_text(chunk)

    async def _edit(self, text: str) -> None:
        await self._bot.edit_message_text(
            chat_id=self._chat_id, message_id=self._message_id, text=text
        )
