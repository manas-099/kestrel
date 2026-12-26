"""Integration tests for main.build_runtime(): the real composition root.

The runtime is built by main.build_runtime() itself (real TelegramTransport,
TaskManager, general subagent, LLMChain), then the two network LLM clients in
the chain are swapped for scripted fakes and Telegram's Bot for a fake.
"""

from __future__ import annotations

import re
from types import SimpleNamespace

import kestrel.main as main_module
from kestrel.config.settings import (
    GroqSettings,
    OpencodeSettings,
    OpenRouterSettings,
    StreamSettings,
    SupervisorSettings,
    TelegramSettings,
)
from kestrel.domain.models import ChatMessage, TaskStatus
from kestrel.infrastructure.llm.chain import LLMChain
from kestrel.infrastructure.subagents.general import PHASE_THINKING
from kestrel.infrastructure.telegram.transport import (
    WELCOME_TEXT,
    TelegramTransport,
)
from tests.helpers import FakeLLM, wait_until

TOKEN = "123456789:AAHfake-token-for-unit-tests-1234567890"
OWNER_ID = 987654321


class FakeBot:
    def __init__(self):
        self.sent: list[dict] = []
        self.actions: list[dict] = []

    async def send_message(self, **kwargs):
        self.sent.append(kwargs)

    async def send_chat_action(self, **kwargs):
        self.actions.append(kwargs)

    async def get_me(self):
        return SimpleNamespace(username="kestrel_bot")


class Recorder:
    def __init__(self):
        self.calls: list[str] = []

    async def __call__(self, text):
        self.calls.append(text)


def patch_runtime_settings(
    monkeypatch,
    *,
    openrouter_api_key: str = "or-test-key",
    groq_api_key: str = "groq-test-key",
) -> None:
    values = {
        "telegram": TelegramSettings(
            _env_file=None, TELEGRAM_BOT_TOKEN=TOKEN, ALLOWED_USER_ID=str(OWNER_ID)
        ),
        "supervisor": SupervisorSettings(
            _env_file=None, CHAIN="openrouter,groq", HISTORY_TURNS=6, MAX_TOKENS=800, TEMPERATURE=0.2
        ),
        "opencode": OpencodeSettings(
            _env_file=None,
            OPENCODE_CMD="opencode-not-installed-in-tests",
            RUN_TIMEOUT_MIN="60",
            JOB_SEARCH_ETA_MIN="10",
            JOB_SEARCH_ETA_MAX="40",
            SYSTEM_PROMPT_FILE="system_prompt.md",
            RUNS_DIR="runs",
            ALLOWED_LINK_HOSTS="gemini.google.com,g.co",
        ),
        "openrouter": OpenRouterSettings(
            _env_file=None,
            API_KEY=openrouter_api_key,
            MODEL_NAME="openrouter/free",
            API_URL="https://openrouter.invalid/api/v1/chat/completions",
            RETRY_DELAY_SECONDS=0.0,
        ),
        "groq": GroqSettings(
            _env_file=None,
            API_KEY=groq_api_key,
            PRIMARY_MODEL="openai/gpt-oss-120b",
            FALLBACK_MODEL="openai/gpt-oss-20b",
            RETRY_DELAY_SECONDS=0.0,
        ),
        "stream": StreamSettings(_env_file=None, ENABLED=False),
    }
    for name, value in values.items():
        monkeypatch.setattr(main_module, f"get_{name}_settings", lambda value=value: value)


def build_transport(
    monkeypatch,
    *,
    openrouter=None,
    groq=None,
    openrouter_api_key: str = "or-test-key",
    groq_api_key: str = "groq-test-key",
):
    patch_runtime_settings(
        monkeypatch,
        openrouter_api_key=openrouter_api_key,
        groq_api_key=groq_api_key,
    )
    transport, llm = main_module.build_runtime()
    bot = FakeBot()
    transport.app.bot = bot
    if openrouter is not None and "openrouter" in llm.backends:
        llm.backends["openrouter"] = openrouter
    if groq is not None and "groq" in llm.backends:
        llm.backends["groq"] = groq
    return SimpleNamespace(
        transport=transport, llm=llm, bot=bot, openrouter=openrouter, groq=groq
    )


def owner_update(text: str, *, user_id: int = OWNER_ID, chat_id: int = OWNER_ID):
    return SimpleNamespace(
        effective_message=SimpleNamespace(text=text, chat_id=chat_id),
        effective_user=SimpleNamespace(id=user_id, username="owner"),
    )


def task_id_from(reply: str) -> str:
    match = re.search(r"\(task ([^)]+)\)", reply)
    assert match, f"no task id in reply: {reply!r}"
    return match.group(1)


# --------------------------------------------------------------------------- #
# wiring                                                                         #
# --------------------------------------------------------------------------- #
async def test_build_runtime_wires_owner_messages_through_chain_to_telegram_replies(monkeypatch):
    openrouter = FakeLLM(
        ['{"action": "chat", "message": "Hello owner!"}'], backend_name="openrouter"
    )
    groq = FakeLLM([], backend_name="groq")
    stack = build_transport(monkeypatch, openrouter=openrouter, groq=groq)

    assert isinstance(stack.transport, TelegramTransport)
    assert isinstance(stack.llm, LLMChain)
    assert stack.llm.order == ["openrouter", "groq"]
    assert stack.transport._handler is not None
    assert stack.transport._shutdown_hook is not None

    await stack.transport._on_message(owner_update("  hi  "), None)

    assert stack.bot.sent == [{"chat_id": OWNER_ID, "text": "Hello owner!"}]
    assert stack.bot.actions[0]["chat_id"] == OWNER_ID
    assert stack.bot.actions[0]["action"].value == "typing"
    assert stack.llm.last_backend_used == "openrouter"
    assert len(openrouter.calls) == 1
    assert openrouter.calls[0]["turns"] == [ChatMessage(role="user", content="hi")]
    assert "CURRENT TASK STATE:" in openrouter.calls[0]["system_prompt"]
    assert "- opencode (Job search):" in openrouter.calls[0]["system_prompt"]
    assert "- general (General task):" in openrouter.calls[0]["system_prompt"]
    assert groq.calls == []

    await stack.transport._post_shutdown(stack.transport.app)


async def test_build_runtime_skips_openrouter_without_its_key(monkeypatch):
    openrouter = FakeLLM([], backend_name="openrouter")
    groq = FakeLLM(
        ['{"action": "chat", "message": "Groq only today."}'], backend_name="groq"
    )
    stack = build_transport(
        monkeypatch,
        openrouter=openrouter,
        groq=groq,
        openrouter_api_key="",
    )

    assert stack.llm.order == ["groq"]
    assert list(stack.llm.backends) == ["groq"]

    await stack.transport._on_message(owner_update("hi"), None)

    assert stack.bot.sent == [{"chat_id": OWNER_ID, "text": "Groq only today."}]
    assert stack.llm.last_backend_used == "groq"
    assert stack.openrouter.calls == []


async def test_start_command_welcomes_the_owner_and_strangers_are_ignored(monkeypatch):
    openrouter = FakeLLM(['{"action": "chat", "message": "should not be reached"}'], backend_name="openrouter")
    groq = FakeLLM([], backend_name="groq")
    stack = build_transport(monkeypatch, openrouter=openrouter, groq=groq)

    start_update = SimpleNamespace(
        effective_message=SimpleNamespace(
            text="/start", chat_id=OWNER_ID, reply_text=Recorder()
        ),
        effective_user=SimpleNamespace(id=OWNER_ID, username="owner"),
    )
    await stack.transport._start_cmd(start_update, None)
    assert start_update.effective_message.reply_text.calls == [WELCOME_TEXT]

    await stack.transport._on_message(
        owner_update("hello", user_id=OWNER_ID + 1), None
    )

    assert stack.bot.sent == []
    assert stack.bot.actions == []
    assert stack.openrouter.calls == []
    assert stack.llm.last_backend_used is None


# --------------------------------------------------------------------------- #
# end-to-end flows through the wired runtime                                     #
# --------------------------------------------------------------------------- #
async def test_start_status_and_cancel_flow_through_the_wired_runtime(monkeypatch):
    openrouter = FakeLLM(
        [
            '{"action": "start_task", "subagent": "general", "task": "collect notes"}',
            '{"action": "chat", "message": "The general task is in progress."}',
            '{"action": "cancel_task"}',
        ],
        backend_name="openrouter",
    )
    groq = FakeLLM([], backend_name="groq")
    stack = build_transport(monkeypatch, openrouter=openrouter, groq=groq)
    use_case = stack.transport._handler.__self__
    registry = use_case._registry
    try:
        await stack.transport._on_message(owner_update("start collecting notes"), None)

        start_reply = stack.bot.sent[-1]["text"]
        assert start_reply.startswith("Started general task (task ")
        assert "Typical duration: 2 sec to 6 sec." in start_reply
        task_id = task_id_from(start_reply)

        await wait_until(
            lambda: registry.active() is not None
            and registry.active().id == task_id
            and registry.active().phase == PHASE_THINKING
        )

        await stack.transport._on_message(owner_update("what is it doing?"), None)

        assert stack.bot.sent[-1]["text"] == "The general task is in progress."
        status_prompt = openrouter.calls[1]["system_prompt"]
        assert (
            f"ACTIVE TASK: General task (task {task_id}, subagent 'general') is running for"
            in status_prompt
        )
        assert f"Current phase: {PHASE_THINKING}." in status_prompt
        assert "Typical total duration: 2 sec to 6 sec." in status_prompt

        await stack.transport._on_message(owner_update("stop it"), None)

        assert stack.bot.sent[-1]["text"] == f"Cancelled general task (task {task_id})."
        assert registry.get(task_id).status is TaskStatus.CANCELLED
        assert registry.active() is None
        # Only the three replies above: a cancelled task sends no finish message.
        assert len(stack.bot.sent) == 3
        assert len(stack.bot.actions) == 3
        assert stack.llm.last_backend_used == "openrouter"
        assert groq.calls == []
    finally:
        await use_case._tasks.shutdown()


async def test_telegram_shutdown_hook_cancels_running_tasks(monkeypatch):
    openrouter = FakeLLM(
        ['{"action": "start_task", "task": "long job"}'], backend_name="openrouter"
    )
    groq = FakeLLM([], backend_name="groq")
    stack = build_transport(monkeypatch, openrouter=openrouter, groq=groq)
    use_case = stack.transport._handler.__self__
    registry = use_case._registry

    await stack.transport._on_message(owner_update("start a long job"), None)

    start_reply = stack.bot.sent[0]["text"]
    task_id = task_id_from(start_reply)
    await wait_until(
        lambda: registry.active() is not None
        and registry.active().id == task_id
        and registry.active().phase == PHASE_THINKING
    )

    await stack.transport._post_shutdown(stack.transport.app)

    assert registry.get(task_id).status is TaskStatus.CANCELLED
    assert registry.active() is None
    assert len(stack.bot.sent) == 1  # start reply only; no completion notification
    assert len(stack.bot.actions) == 1
