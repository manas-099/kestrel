"""Unit tests for TelegramReplyStream."""

from __future__ import annotations

from types import SimpleNamespace

from telegram.error import BadRequest, RetryAfter, TelegramError

from kestrel.infrastructure.telegram.reply_stream import TelegramReplyStream


class FakeBot:
    def __init__(self):
        self.sent: list[str] = []
        self.edits: list[tuple[int, str]] = []
        self._id = 0
        self.edit_error: BaseException | None = None

    async def send_message(self, chat_id, text):
        self._id += 1
        self.sent.append(text)
        return SimpleNamespace(message_id=self._id)

    async def edit_message_text(self, chat_id, message_id, text):
        if self.edit_error is not None:
            err = self.edit_error
            self.edit_error = None
            raise err
        self.edits.append((message_id, text))


class FakeClock:
    def __init__(self, start: float = 100.0):
        self.now = start

    def __call__(self) -> float:
        return self.now


async def test_first_push_sends_immediately_with_cursor():
    bot = FakeBot()
    sent_fallback: list[str] = []

    async def send_text(t: str):
        sent_fallback.append(t)

    stream = TelegramReplyStream(bot, 42, send_text, clock=FakeClock())
    await stream.push("Hi")

    assert bot.sent == ["Hi \u258c"]
    assert bot.edits == []
    assert sent_fallback == []


async def test_pushes_respect_interval_and_min_chars():
    bot = FakeBot()
    clock = FakeClock(10.0)
    stream = TelegramReplyStream(
        bot, 42, lambda t: None, min_interval=1.0, min_chars=10, clock=clock
    )

    await stream.push("Hello")
    assert len(bot.sent) == 1

    # Too soon
    clock.now = 10.5
    await stream.push(" wo")
    assert bot.edits == []

    # Enough time, but not enough new chars (3 < 10)
    clock.now = 12.0
    await stream.push("")
    assert bot.edits == []

    # Enough time and enough new chars (12 >= 10)
    await stream.push("rld!12345")
    assert bot.edits == [(1, "Hello world!12345 \u258c")]


async def test_finish_edits_to_final_text_without_cursor():
    bot = FakeBot()
    stream = TelegramReplyStream(bot, 42, lambda t: None, clock=FakeClock())
    await stream.push("Hel")
    await stream.finish("Hello!")

    assert bot.edits == [(1, "Hello!")]


async def test_finish_splits_long_final_text_into_edit_and_new_messages():
    bot = FakeBot()
    fallback_sent: list[str] = []

    async def send_text(t: str):
        fallback_sent.append(t)

    stream = TelegramReplyStream(bot, 42, send_text, clock=FakeClock())
    await stream.push("Start")
    long_text = "a" * 9000
    await stream.finish(long_text)

    assert len(bot.edits) == 1
    assert bot.edits[0][1] == "a" * 4000
    assert "".join([bot.edits[0][1], *fallback_sent]) == long_text
    assert len(fallback_sent) == 2


async def test_bad_request_not_modified_is_swallowed():
    bot = FakeBot()
    stream = TelegramReplyStream(
        bot, 42, lambda t: None, min_interval=0.5, min_chars=1, clock=FakeClock()
    )
    await stream.push("Hi")
    bot.edit_error = BadRequest("Message is not modified")
    await stream.finish("Hi")
    assert bot.edits == []


async def test_retry_after_skips_edits_until_cooldown_passes():
    bot = FakeBot()
    clock = FakeClock(10.0)
    stream = TelegramReplyStream(
        bot, 42, lambda t: None, min_interval=0.5, min_chars=2, clock=clock
    )
    await stream.push("Hi")

    clock.now = 11.0
    bot.edit_error = RetryAfter(5)
    await stream.push(" there")
    assert bot.edits == []

    # Still blocked at 14.0
    clock.now = 14.0
    await stream.push(" friend")
    assert bot.edits == []

    # Unblocked at 16.0
    clock.now = 16.0
    await stream.push("!")
    assert bot.edits == [(1, "Hi there friend! \u258c")]


async def test_generic_telegram_error_makes_finish_send_new_messages():
    bot = FakeBot()
    fallback_sent: list[str] = []

    async def send_text(t: str):
        fallback_sent.append(t)

    clock = FakeClock(10.0)
    stream = TelegramReplyStream(
        bot, 42, send_text, min_interval=0.5, min_chars=1, clock=clock
    )
    await stream.push("Hi")
    clock.now = 11.0
    bot.edit_error = TelegramError("edit failed")
    await stream.push(" there")
    await stream.finish("Final answer")

    assert fallback_sent == ["Final answer"]


async def test_finish_without_pushes_sends_normally():
    bot = FakeBot()
    fallback_sent: list[str] = []

    async def send_text(t: str):
        fallback_sent.append(t)

    stream = TelegramReplyStream(bot, 42, send_text, clock=FakeClock())
    await stream.finish("Started task 1.")

    assert bot.sent == []
    assert bot.edits == []
    assert fallback_sent == ["Started task 1."]
