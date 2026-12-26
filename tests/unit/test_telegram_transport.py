"""Unit tests for TelegramTransport (no network: fake Bot object)."""

from __future__ import annotations

import logging
from types import SimpleNamespace

import pytest
from telegram.constants import ChatAction
from telegram.error import Conflict, InvalidToken, NetworkError, TelegramError, TimedOut

import kestrel.infrastructure.telegram.transport as transport_module
from kestrel.infrastructure.telegram.transport import (
    MAX_MESSAGE_CHARS,
    WELCOME_TEXT,
    TelegramTransport,
    split_message,
)

TOKEN = "123456789:AAHfake-token-for-unit-tests-1234567890"
OWNER_ID = 123456789


class AsyncRecorder:
    def __init__(self):
        self.calls: list[tuple[tuple, dict]] = []

    async def __call__(self, *args, **kwargs):
        self.calls.append((args, kwargs))


class FakeBot:
    def __init__(self, failures=(), error: BaseException | None = None, username: str = "kestrel_bot"):
        self.sent: list[dict] = []
        self.actions: list[dict] = []
        self.failures = list(failures)
        self.error = error
        self.username = username

    async def send_message(self, **kwargs):
        if self.failures:
            raise self.failures.pop(0)
        if self.error is not None:
            raise self.error
        self.sent.append(kwargs)

    async def send_chat_action(self, **kwargs):
        self.actions.append(kwargs)

    async def get_me(self):
        return SimpleNamespace(username=self.username)


@pytest.fixture
def transport():
    t = TelegramTransport(TOKEN, OWNER_ID)
    t.app.bot = FakeBot()
    return t


def make_update(
    text: str | None = "hello",
    *,
    user_id: int = OWNER_ID,
    chat_id: int | None = None,
    username: str = "owner",
    user=None,
    message=None,
):
    if message is None:
        message = SimpleNamespace(
            text=text,
            chat_id=OWNER_ID if chat_id is None else chat_id,
            reply_text=AsyncRecorder(),
        )
    if user is None:
        user = SimpleNamespace(id=user_id, username=username)
    return SimpleNamespace(effective_message=message, effective_user=user)


# --------------------------------------------------------------------------- #
# split_message                                                                  #
# --------------------------------------------------------------------------- #
def test_default_limit_is_4000():
    assert MAX_MESSAGE_CHARS == 4000


def test_short_text_is_one_chunk():
    assert split_message("hello") == ["hello"]


@pytest.mark.parametrize("blank", ["", "   ", "\n\t "])
def test_blank_text_gets_placeholder(blank):
    assert split_message(blank) == ["(empty reply)"]


def test_none_text_gets_placeholder():
    assert split_message(None) == ["(empty reply)"]  # type: ignore[arg-type]


def test_text_exactly_at_the_limit_is_not_split():
    text = "a" * 50
    assert split_message(text, limit=50) == [text]


def test_hard_word_without_breaks_is_cut_at_the_limit():
    chunks = split_message("a" * 25, limit=10)
    assert chunks == ["a" * 10, "a" * 10, "a" * 5]
    assert all(len(chunk) <= 10 for chunk in chunks)


def test_prefers_newline_boundary_in_the_second_half():
    assert split_message("hello\nworld", limit=8) == ["hello", "world"]


def test_prefers_space_boundary_in_the_second_half():
    assert split_message("hello world", limit=7) == ["hello", " world"]


def test_hard_cuts_when_the_only_space_is_too_early():
    assert split_message("ab cdefghij", limit=8) == ["ab cdefg", "hij"]


def test_9000_chars_split_under_the_real_limit():
    chunks = split_message("x" * 9000)
    assert [len(chunk) for chunk in chunks] == [4000, 4000, 1000]
    assert "".join(chunks) == "x" * 9000


def test_many_lines_all_chunks_respect_the_limit_and_keep_all_words():
    lines = [f"line {index:03d} " + "y" * 30 for index in range(200)]
    text = "\n".join(lines)

    chunks = split_message(text, limit=500)

    assert len(chunks) > 1
    assert all(0 < len(chunk) <= 500 for chunk in chunks)
    assert " ".join(" ".join(chunks).split()) == " ".join(text.split())


# --------------------------------------------------------------------------- #
# authorization                                                                  #
# --------------------------------------------------------------------------- #
def test_authorized_only_for_the_owner(transport):
    assert transport._authorized(make_update()) is True
    assert transport._authorized(make_update(user_id=OWNER_ID + 1)) is False
    assert transport._authorized(SimpleNamespace(effective_user=None)) is False


async def test_start_command_sends_welcome_to_owner(transport):
    update = make_update("/start")
    await transport._start_cmd(update, None)
    assert update.effective_message.reply_text.calls == [((WELCOME_TEXT,), {})]


async def test_start_command_ignores_strangers(transport):
    update = make_update("/start", user_id=42, username="stranger")
    await transport._start_cmd(update, None)
    assert update.effective_message.reply_text.calls == []


# --------------------------------------------------------------------------- #
# _on_message routing                                                            #
# --------------------------------------------------------------------------- #
async def test_owner_message_is_forwarded_to_the_bound_handler(transport):
    received: list[str] = []

    async def handler(text: str) -> str:
        received.append(text)
        return "reply text"

    transport.bind(handler)
    update = make_update("  hello there  ", chat_id=OWNER_ID)

    await transport._on_message(update, None)

    assert received == ["hello there"]
    assert transport.app.bot.actions == [{"chat_id": OWNER_ID, "action": ChatAction.TYPING}]
    assert transport.app.bot.sent == [{"chat_id": OWNER_ID, "text": "reply text"}]


async def test_message_without_a_handler_gets_wiring_error(transport):
    await transport._on_message(make_update("hello"), None)

    assert transport.app.bot.actions == []
    assert transport.app.bot.sent == [
        {"chat_id": OWNER_ID, "text": "I'm not wired up correctly yet (no message handler)."}
    ]


async def test_handler_crash_is_caught_and_reported_to_owner(transport):
    async def boom(text: str) -> str:
        raise RuntimeError("boom")

    transport.bind(boom)

    await transport._on_message(make_update("hello"), None)

    assert transport.app.bot.sent == [
        {
            "chat_id": OWNER_ID,
            "text": (
                "Something went wrong while handling that message. "
                "Details are in kestrel.log."
            ),
        }
    ]


async def test_unauthorized_message_is_ignored(transport):
    called = []

    async def handler(text: str) -> str:
        called.append(text)
        return "should not be sent"

    transport.bind(handler)
    await transport._on_message(make_update("hello", user_id=999, username="stranger"), None)

    assert called == []
    assert transport.app.bot.sent == []
    assert transport.app.bot.actions == []


@pytest.mark.parametrize("blank", ["", "   ", "\n"])
async def test_blank_message_text_is_ignored(transport, blank):
    called = []

    async def handler(text: str) -> str:
        called.append(text)
        return "nope"

    transport.bind(handler)
    await transport._on_message(make_update(blank), None)
    assert called == []
    assert transport.app.bot.sent == []
    assert transport.app.bot.actions == []


async def test_message_without_user_or_message_is_ignored(transport):
    await transport._on_message(
        SimpleNamespace(effective_message=make_update().effective_message, effective_user=None), None
    )
    await transport._on_message(
        SimpleNamespace(effective_message=None, effective_user=SimpleNamespace(id=OWNER_ID, username="owner")),
        None,
    )
    assert transport.app.bot.sent == []


# --------------------------------------------------------------------------- #
# send                                                                           #
# --------------------------------------------------------------------------- #
async def test_send_splits_long_text_into_separate_messages(transport):
    await transport.send("x" * 9000)

    sent = transport.app.bot.sent
    assert [len(item["text"]) for item in sent] == [4000, 4000, 1000]
    assert {item["chat_id"] for item in sent} == {OWNER_ID}


async def test_send_replaces_empty_text(transport):
    await transport.send("   ")
    assert transport.app.bot.sent == [{"chat_id": OWNER_ID, "text": "(empty reply)"}]


async def test_send_retries_network_errors_then_succeeds(transport, monkeypatch):
    transport.app.bot = FakeBot(failures=[NetworkError("flaky 1"), NetworkError("flaky 2")])
    sleeps: list[float] = []

    async def fake_sleep(seconds):
        sleeps.append(seconds)

    monkeypatch.setattr(transport_module.asyncio, "sleep", fake_sleep)

    await transport.send("hi")

    assert transport.app.bot.sent == [{"chat_id": OWNER_ID, "text": "hi"}]
    assert sleeps == [2, 4]


async def test_send_gives_up_after_three_network_failures_without_raising(transport, monkeypatch):
    transport.app.bot = FakeBot(failures=[NetworkError("1"), TimedOut("2"), NetworkError("3")])
    sleeps: list[float] = []

    async def fake_sleep(seconds):
        sleeps.append(seconds)

    monkeypatch.setattr(transport_module.asyncio, "sleep", fake_sleep)

    await transport.send("hi")

    assert len(transport.app.bot.failures) == 0  # all scripted failures were used
    assert transport.app.bot.sent == []
    assert sleeps == [2, 4, 6]


async def test_send_does_not_retry_non_network_telegram_errors(transport, monkeypatch):
    transport.app.bot = FakeBot(error=TelegramError("chat not found"))
    sleeps: list[float] = []

    async def fake_sleep(seconds):
        sleeps.append(seconds)

    monkeypatch.setattr(transport_module.asyncio, "sleep", fake_sleep)

    await transport.send("hi")

    assert transport.app.bot.sent == []
    assert sleeps == []


async def test_send_retries_each_chunk_independently(transport, monkeypatch):
    transport.app.bot = FakeBot(failures=[NetworkError("first chunk failed")])
    sleeps: list[float] = []

    async def fake_sleep(seconds):
        sleeps.append(seconds)

    monkeypatch.setattr(transport_module.asyncio, "sleep", fake_sleep)

    await transport.send("a" * 50, )  # short; single chunk
    assert transport.app.bot.sent == [{"chat_id": OWNER_ID, "text": "a" * 50}]
    assert sleeps == [2]


# --------------------------------------------------------------------------- #
# error handler and lifecycle                                                    #
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize(
    ("error", "level", "needle"),
    [
        (Conflict("other getUpdates running"), logging.CRITICAL, "Another copy of this bot is already running"),
        (TimedOut("slow"), logging.WARNING, "Network problem talking to Telegram"),
        (NetworkError("down"), logging.WARNING, "Network problem talking to Telegram"),
        (InvalidToken("bad token"), logging.CRITICAL, "Telegram rejected the bot token"),
        (TelegramError("oops"), logging.ERROR, "Unhandled error in a handler"),
    ],
    ids=["conflict", "timed-out", "network", "invalid-token", "other"],
)
async def test_on_error_logs_by_error_type(transport, caplog, error, level, needle):
    with caplog.at_level(logging.INFO, logger="kestrel.telegram"):
        await transport._on_error(None, SimpleNamespace(error=error))
    matching = [r for r in caplog.records if r.name == "kestrel.telegram"]
    assert any(r.levelno == level and needle in r.getMessage() for r in matching), [
        (r.levelno, r.getMessage()) for r in matching
    ]


async def test_post_init_logs_connected_bot(transport, caplog):
    with caplog.at_level(logging.INFO, logger="kestrel.telegram"):
        await transport._post_init(transport.app)
    assert any(
        "Connected to Telegram as @kestrel_bot" in r.getMessage()
        and str(OWNER_ID) in r.getMessage()
        for r in caplog.records
    )


async def test_post_shutdown_runs_the_registered_hook(transport):
    calls: list[str] = []

    async def hook():
        calls.append("called")

    transport.set_shutdown_hook(hook)
    await transport._post_shutdown(transport.app)
    assert calls == ["called"]


async def test_post_shutdown_without_hook_is_a_noop(transport):
    await transport._post_shutdown(transport.app)


async def test_post_shutdown_swallows_hook_errors(transport, caplog):
    async def hook():
        raise RuntimeError("hook boom")

    transport.set_shutdown_hook(hook)
    with caplog.at_level(logging.ERROR, logger="kestrel.telegram"):
        await transport._post_shutdown(transport.app)
    assert any("shutdown hook failed" in r.getMessage() for r in caplog.records)


def test_run_polls_with_pending_updates_dropped(transport, monkeypatch):
    calls: list[dict] = []
    monkeypatch.setattr(transport.app, "run_polling", lambda **kwargs: calls.append(kwargs))
    transport.run()
    assert calls == [{"drop_pending_updates": True}]


async def test_bind_streaming_passes_on_delta_and_finishes(transport):
    async def send_message(chat_id, text):
        transport.app.bot.sent.append({"chat_id": chat_id, "text": text})
        return SimpleNamespace(message_id=99)

    edits: list[dict] = []

    async def edit_message_text(chat_id, message_id, text):
        edits.append({"chat_id": chat_id, "message_id": message_id, "text": text})

    transport.app.bot.send_message = send_message
    transport.app.bot.edit_message_text = edit_message_text

    async def handler(text: str, *, on_delta=None) -> str:
        assert on_delta is not None
        await on_delta("Hello ")
        await on_delta("world")
        return "Hello world"

    transport.bind(handler, streaming=True)
    await transport._on_message(make_update("hi"), None)

    assert transport.app.bot.sent == [{"chat_id": OWNER_ID, "text": "Hello  \u258c"}]
    assert edits == [{"chat_id": OWNER_ID, "message_id": 99, "text": "Hello world"}]


async def test_bind_non_streaming_calls_handler_without_on_delta(transport):
    seen: list[str] = []

    async def handler(text: str) -> str:
        seen.append(text)
        return "plain reply"

    transport.bind(handler, streaming=False)
    await transport._on_message(make_update("hi"), None)

    assert seen == ["hi"]
    assert transport.app.bot.sent == [{"chat_id": OWNER_ID, "text": "plain reply"}]
