"""Telegram adapter: drives the supervisor use case from owner messages and
implements ChatTransportPort so tasks/use cases can send plain-text replies.

Owner-only: every other user id is ignored and logged. Polling drops updates
that arrived while the bot was offline so old messages cannot trigger runs.
"""

from __future__ import annotations

import asyncio
import logging
from typing import Awaitable, Callable

from telegram import Update
from telegram.constants import ChatAction
from telegram.error import Conflict, InvalidToken, NetworkError, TelegramError, TimedOut
from telegram.ext import (
    Application,
    ApplicationBuilder,
    CommandHandler,
    ContextTypes,
    MessageHandler,
    filters,
)

from kestrel.domain.ports import ChatTransportPort

logger = logging.getLogger("kestrel.telegram")

MAX_MESSAGE_CHARS = 4000  # Telegram hard limit is 4096; keep a margin

WELCOME_TEXT = (
    "Hi! I'm Kestrel, your supervisor agent. "
    "Tell me to run a job search, or give me any other task. "
    "You can ask me anytime what I'm doing or how long it will take."
)


def split_message(text: str, limit: int = MAX_MESSAGE_CHARS) -> list[str]:
    """Split long replies on newline/space boundaries so Telegram accepts them."""
    text = text or ""
    if not text.strip():
        return ["(empty reply)"]
    chunks: list[str] = []
    while len(text) > limit:
        cut = text.rfind("\n", 0, limit)
        if cut < limit // 2:
            cut = text.rfind(" ", 0, limit)
        if cut < limit // 2:
            cut = limit
        chunks.append(text[:cut].rstrip())
        text = text[cut:].lstrip("\n")
    if text.strip():
        chunks.append(text)
    return chunks


class TelegramTransport(ChatTransportPort):
    def __init__(
        self,
        token: str,
        allowed_user_id: int,
        *,
        stream_edit_interval: float = 1.0,
        stream_min_chars: int = 20,
    ):
        self._allowed_user_id = allowed_user_id
        self._stream_edit_interval = stream_edit_interval
        self._stream_min_chars = stream_min_chars
        self._handler: Callable[..., Awaitable[str]] | None = None
        self._streaming = False
        self._shutdown_hook: Callable[[], Awaitable[None]] | None = None

        self.app: Application = (
            ApplicationBuilder()
            .token(token)
            .post_init(self._post_init)
            .post_shutdown(self._post_shutdown)
            .build()
        )
        self.app.add_handler(CommandHandler("start", self._start_cmd))
        self.app.add_handler(
            MessageHandler(filters.TEXT & filters.UpdateType.MESSAGE, self._on_message)
        )
        self.app.add_error_handler(self._on_error)

    # ------------------------------------------------------------------ wiring
    def bind(self, handler: Callable[..., Awaitable[str]], *, streaming: bool = False) -> None:
        """Register the function that turns owner text into the reply text."""
        self._handler = handler
        self._streaming = streaming

    def set_shutdown_hook(self, hook: Callable[[], Awaitable[None]]) -> None:
        self._shutdown_hook = hook

    # ------------------------------------------------------------------ lifecycle
    async def _post_init(self, app: Application) -> None:
        me = await app.bot.get_me()
        logger.info(
            "Connected to Telegram as @%s. Waiting for messages from user id %s.",
            me.username, self._allowed_user_id,
        )

    async def _post_shutdown(self, app: Application) -> None:
        if self._shutdown_hook is None:
            return
        try:
            await self._shutdown_hook()
        except Exception:
            logger.exception("shutdown hook failed")

    def run(self) -> None:
        self.app.run_polling(drop_pending_updates=True)

    # ------------------------------------------------------------------ incoming
    def _authorized(self, update: Update) -> bool:
        user = update.effective_user
        return bool(user and user.id == self._allowed_user_id)

    async def _start_cmd(self, update: Update, ctx: ContextTypes.DEFAULT_TYPE) -> None:
        if not self._authorized(update):
            user = update.effective_user
            logger.warning(
                "Ignored /start from unauthorized user id=%s username=%s",
                getattr(user, "id", None), getattr(user, "username", None),
            )
            return
        logger.info("/start from the owner")
        if update.effective_message:
            await update.effective_message.reply_text(WELCOME_TEXT)

    async def _on_message(self, update: Update, ctx: ContextTypes.DEFAULT_TYPE) -> None:
        msg, user = update.effective_message, update.effective_user
        if msg is None or user is None:
            return
        if not self._authorized(update):
            # The id is logged so a wrong ALLOWED_USER_ID is easy to spot.
            logger.warning(
                "Ignored message from unauthorized user id=%s username=%s", user.id, user.username
            )
            return

        text = (msg.text or "").strip()
        if not text:
            return
        logger.info("Message received: %r", text[:200])

        if self._handler is None:
            await self.send("I'm not wired up correctly yet (no message handler).")
            return

        try:
            await self.app.bot.send_chat_action(chat_id=msg.chat_id, action=ChatAction.TYPING)
        except Exception:
            pass  # typing indicator is cosmetic

        if self._streaming:
            from kestrel.infrastructure.telegram.reply_stream import TelegramReplyStream

            stream = TelegramReplyStream(
                self.app.bot,
                msg.chat_id,
                self._send_chunk,
                min_interval=self._stream_edit_interval,
                min_chars=self._stream_min_chars,
            )
            try:
                reply = await self._handler(text, on_delta=stream.push)
            except Exception:
                logger.exception("Handler crashed while processing a message")
                reply = (
                    "Something went wrong while handling that message. Details are in kestrel.log."
                )
            await stream.finish(reply)
            return

        try:
            reply = await self._handler(text)
        except Exception:
            logger.exception("Handler crashed while processing a message")
            reply = "Something went wrong while handling that message. Details are in kestrel.log."
        await self.send(reply)

    async def _on_error(self, update: object, ctx: ContextTypes.DEFAULT_TYPE) -> None:
        err = ctx.error
        if isinstance(err, Conflict):
            logger.critical(
                "Another copy of this bot is already running with the same token. "
                "Close the other terminal or process, then start again."
            )
        elif isinstance(err, (TimedOut, NetworkError)):
            logger.warning("Network problem talking to Telegram: %s (it will retry)", err)
        elif isinstance(err, InvalidToken):
            logger.critical("Telegram rejected the bot token. Check TELEGRAM_BOT_TOKEN in .env.")
        else:
            logger.error("Unhandled error in a handler", exc_info=err)

    # ------------------------------------------------------------------ outbound
    async def send(self, text: str) -> None:
        """ChatTransportPort: send plain text, split if needed, never raises."""
        for chunk in split_message(text):
            await self._send_chunk(chunk)

    async def _send_chunk(self, chunk: str, retries: int = 3) -> bool:
        for attempt in range(1, retries + 1):
            try:
                await self.app.bot.send_message(chat_id=self._allowed_user_id, text=chunk)
                return True
            except (NetworkError, TimedOut) as exc:
                logger.warning(
                    "Telegram send failed (attempt %d/%d): %s", attempt, retries, exc
                )
                await asyncio.sleep(2 * attempt)
            except TelegramError as exc:
                logger.error("Telegram rejected the message: %s", exc)
                return False
        logger.error("gave up sending after %d attempts: %.100s", retries, chunk)
        return False
