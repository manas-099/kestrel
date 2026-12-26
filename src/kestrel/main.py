"""Kestrel entrypoint: the composition root.

Validates config, constructs adapters and use cases, wires them together and
starts Telegram polling. This is the only module that knows both concrete
adapters and application use cases.
"""

from __future__ import annotations

import logging
import re
import shutil
import sys

from telegram.error import InvalidToken, NetworkError

from kestrel.application.handle_message import HandleMessageUseCase
from kestrel.application.task_manager import TaskManager
from kestrel.config.logging_config import setup_logging
from kestrel.config.settings import (
    PROJECT_ROOT,
    get_groq_settings,
    get_logging_settings,
    get_opencode_settings,
    get_openrouter_settings,
    get_stream_settings,
    get_supervisor_settings,
    get_telegram_settings,
)
from kestrel.domain.exceptions import ConfigError, KestrelError
from kestrel.infrastructure.llm.llm_factory import LLMClientFactory
from kestrel.infrastructure.state.in_memory_conversation import InMemoryConversation
from kestrel.infrastructure.state.in_memory_registry import InMemoryTaskRegistry
from kestrel.infrastructure.subagents.general import GeneralSubagent
from kestrel.infrastructure.subagents.opencode.adapter import OpencodeSubagent
from kestrel.infrastructure.subagents.opencode.result import read_text
from kestrel.infrastructure.subagents.opencode.task_template import find_placeholders
from kestrel.infrastructure.telegram.transport import TelegramTransport

logger = logging.getLogger("kestrel.main")

TOKEN_RE = re.compile(r"\d{5,}:[A-Za-z0-9_-]{30,}")


def validate_config() -> list[str]:
    """Return a list of user-fixable configuration problems (empty = OK)."""
    problems: list[str] = []
    if not (PROJECT_ROOT / ".env").exists():
        problems.append(
            f".env not found in {PROJECT_ROOT}. Copy .env.example to .env and fill it in."
        )

    telegram = get_telegram_settings()
    if not TOKEN_RE.fullmatch(telegram.TELEGRAM_BOT_TOKEN.strip()):
        problems.append(
            "TELEGRAM_BOT_TOKEN is missing or malformed. Get it from @BotFather "
            "(it looks like 123456789:ABC...)."
        )
    raw_id = telegram.ALLOWED_USER_ID.strip()
    if not raw_id.isdigit() or int(raw_id) == 0:
        problems.append(
            "ALLOWED_USER_ID must be your numeric Telegram id (digits only), "
            f"but .env has {raw_id!r}."
        )

    opencode = get_opencode_settings()
    raw_timeout = opencode.RUN_TIMEOUT_MIN.strip()
    if not raw_timeout.isdigit() or int(raw_timeout) <= 0:
        problems.append(f"RUN_TIMEOUT_MIN must be a positive whole number, got {raw_timeout!r}.")
    eta_ok = True
    for label, raw in (
        ("JOB_SEARCH_ETA_MIN", opencode.JOB_SEARCH_ETA_MIN),
        ("JOB_SEARCH_ETA_MAX", opencode.JOB_SEARCH_ETA_MAX),
    ):
        if not raw.strip().isdigit() or int(raw) <= 0:
            eta_ok = False
            problems.append(f"{label} must be a positive whole number of minutes, got {raw!r}.")
    if eta_ok and int(opencode.JOB_SEARCH_ETA_MIN) > int(opencode.JOB_SEARCH_ETA_MAX):
        problems.append("JOB_SEARCH_ETA_MIN must not be greater than JOB_SEARCH_ETA_MAX.")
    if not shutil.which(opencode.OPENCODE_CMD):
        problems.append(
            f"'{opencode.OPENCODE_CMD}' was not found on PATH. Install OpenCode, or set "
            "OPENCODE_CMD in .env to its full path."
        )

    if not get_openrouter_settings().API_KEY.strip() and not get_groq_settings().API_KEY.strip():
        problems.append(
            "No supervisor LLM key found. Set OPENROUTER_API_KEY and/or GROQ_API_KEY in .env."
        )

    stream = get_stream_settings()
    if stream.EDIT_INTERVAL_SECONDS <= 0.3:
        problems.append(
            f"STREAM_EDIT_INTERVAL_SECONDS must be greater than 0.3, got {stream.EDIT_INTERVAL_SECONDS!r}."
        )
    if stream.MIN_CHARS_DELTA < 1:
        problems.append(
            f"STREAM_MIN_CHARS_DELTA must be at least 1, got {stream.MIN_CHARS_DELTA!r}."
        )
    return problems


def build_runtime() -> tuple[TelegramTransport, object]:
    """Composition root: construct adapters, use cases and wire callbacks."""
    telegram = get_telegram_settings()
    supervisor = get_supervisor_settings()
    opencode_settings = get_opencode_settings()
    stream_settings = get_stream_settings()

    llm = LLMClientFactory.build_supervisor_chain(
        supervisor, get_openrouter_settings(), get_groq_settings()
    )

    transport = TelegramTransport(
        token=telegram.TELEGRAM_BOT_TOKEN.strip(),
        allowed_user_id=telegram.allowed_user_id,
        stream_edit_interval=stream_settings.EDIT_INTERVAL_SECONDS,
        stream_min_chars=stream_settings.MIN_CHARS_DELTA,
    )

    registry = InMemoryTaskRegistry()
    conversation = InMemoryConversation(max_turns=supervisor.HISTORY_TURNS)
    subagents = {
        "opencode": OpencodeSubagent(opencode_settings),
        "general": GeneralSubagent(delay_seconds=2.0),
    }
    tasks = TaskManager(registry=registry, subagents=subagents, notifier=transport)
    use_case = HandleMessageUseCase(
        llm=llm,
        registry=registry,
        tasks=tasks,
        conversation=conversation,
        subagents=subagents,
        max_tokens=supervisor.MAX_TOKENS,
        temperature=supervisor.TEMPERATURE,
    )

    transport.bind(use_case.execute, streaming=stream_settings.ENABLED)
    transport.set_shutdown_hook(tasks.shutdown)
    return transport, llm


def main() -> None:
    telegram = get_telegram_settings()
    openrouter = get_openrouter_settings()
    groq = get_groq_settings()

    setup_logging(
        get_logging_settings().LOG_LEVEL,
        secrets=[telegram.TELEGRAM_BOT_TOKEN, openrouter.API_KEY, groq.API_KEY],
    )
    logger.info("Starting Kestrel (python %s, folder %s)", sys.version.split()[0], PROJECT_ROOT)

    problems = validate_config()
    if problems:
        for problem in problems:
            logger.critical("CONFIG: %s", problem)
        logger.critical("Fix the lines above in .env, then run again.")
        sys.exit(1)

    try:
        transport, llm = build_runtime()
    except (ConfigError, KestrelError) as exc:
        logger.critical("CONFIG: %s", exc)
        sys.exit(1)

    opencode_settings = get_opencode_settings()
    prompt_text = read_text(PROJECT_ROOT / opencode_settings.SYSTEM_PROMPT_FILE)
    if find_placeholders(prompt_text):
        logger.warning(
            "system_prompt.md still has [PLACEHOLDERS]. Job searches will be refused "
            "until you fill them in."
        )

    status = llm.status() if hasattr(llm, "status") else {}
    logger.info(
        "supervisor chain order=%s | allowed link hosts: %s",
        status.get("order"), ", ".join(opencode_settings.allowed_hosts),
    )

    try:
        transport.run()
    except InvalidToken:
        logger.critical(
            "Telegram rejected the bot token. Check TELEGRAM_BOT_TOKEN in .env "
            "(if you revoked it in BotFather, paste the new one)."
        )
        sys.exit(1)
    except NetworkError as exc:
        logger.critical("Cannot reach Telegram: %s. Check your internet connection.", exc)
        sys.exit(1)
    except KeyboardInterrupt:
        logger.info("Stopped by user (Ctrl+C)")
    except Exception:
        logger.critical("Bot crashed", exc_info=True)
        sys.exit(1)
    finally:
        logger.info("Bot stopped")


if __name__ == "__main__":
    main()
