"""Runtime configuration read from environment / .env via pydantic-settings.

This is the ONLY place environment variables are read. Every other module
receives settings or plain values through dependency injection (see main.py).
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

# src/kestrel/config/settings.py -> parents[3] == project root (job-bot/)
PROJECT_ROOT = Path(__file__).resolve().parents[3]
_ENV_FILES = (PROJECT_ROOT / ".env", Path(".env"))


class _EnvBase(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=_ENV_FILES,
        env_file_encoding="utf-8",
        extra="ignore",
    )


def _positive_int(raw: str, fallback: int) -> int:
    raw = (raw or "").strip()
    if raw.isdigit() and int(raw) > 0:
        return int(raw)
    return fallback


# --------------------------------------------------------------------------- #
# Telegram                                                                     #
# --------------------------------------------------------------------------- #
class TelegramSettings(_EnvBase):
    TELEGRAM_BOT_TOKEN: str = ""
    ALLOWED_USER_ID: str = ""  # kept as str so validation can explain what is wrong

    @property
    def allowed_user_id(self) -> int:
        return int(self.ALLOWED_USER_ID.strip())


# --------------------------------------------------------------------------- #
# Supervisor agent                                                             #
# --------------------------------------------------------------------------- #
class SupervisorSettings(_EnvBase):
    model_config = SettingsConfigDict(
        env_file=_ENV_FILES, env_file_encoding="utf-8", extra="ignore",
        env_prefix="SUPERVISOR_",
    )

    CHAIN: str = "openrouter,groq"  # tried left to right, valid: openrouter, groq
    HISTORY_TURNS: int = 12         # owner+supervisor exchanges kept as context
    MAX_TOKENS: int = 800
    TEMPERATURE: float = 0.2

    @property
    def chain_order(self) -> list[str]:
        return [name.strip().lower() for name in self.CHAIN.split(",") if name.strip()]


# --------------------------------------------------------------------------- #
# LLM backends (same shape as the reference harness: settings per provider)    #
# --------------------------------------------------------------------------- #
class OpenRouterSettings(_EnvBase):
    model_config = SettingsConfigDict(
        env_file=_ENV_FILES, env_file_encoding="utf-8", extra="ignore",
        env_prefix="OPENROUTER_",
    )

    API_KEY: str = ""
    # Auto-routes across currently available free models; specific :free model
    # ids appear and disappear, so this is the stable primary for the chain.
    MODEL_NAME: str = "openrouter/free"
    API_URL: str = "https://openrouter.ai/api/v1/chat/completions"
    TIMEOUT_SECONDS: int = 30
    MAX_RETRIES: int = 2
    RETRY_DELAY_SECONDS: float = 1.0
    # Free OpenRouter models may not reliably emit constrained JSON; only
    # relevant when a caller passes response_format.
    SUPPORTS_STRUCTURED_OUTPUT: bool = False


class GroqSettings(_EnvBase):
    model_config = SettingsConfigDict(
        env_file=_ENV_FILES, env_file_encoding="utf-8", extra="ignore",
        env_prefix="GROQ_",
    )

    API_KEY: str = ""
    PRIMARY_MODEL: str = "openai/gpt-oss-120b"
    FALLBACK_MODEL: str = "openai/gpt-oss-20b"
    TIMEOUT_SECONDS: int = 30
    MAX_RETRIES_PER_MODEL: int = 2
    RETRY_DELAY_SECONDS: float = 3.0


# --------------------------------------------------------------------------- #
# opencode job-search subagent                                                 #
# --------------------------------------------------------------------------- #
class OpencodeSettings(_EnvBase):
    # Variable names match the original bot's .env so it can be reused as-is.
    OPENCODE_CMD: str = "opencode"
    OPENCODE_ATTACH: str = ""
    RUN_TIMEOUT_MIN: str = "60"
    ALLOWED_LINK_HOSTS: str = "gemini.google.com,g.co,docs.google.com"
    SYSTEM_PROMPT_FILE: str = "system_prompt.md"
    RUNS_DIR: str = "runs"
    JOB_SEARCH_ETA_MIN: str = "10"  # minutes
    JOB_SEARCH_ETA_MAX: str = "40"  # minutes

    @property
    def timeout_seconds(self) -> int:
        return _positive_int(self.RUN_TIMEOUT_MIN, 60) * 60

    @property
    def eta_min_seconds(self) -> int:
        return _positive_int(self.JOB_SEARCH_ETA_MIN, 10) * 60

    @property
    def eta_max_seconds(self) -> int:
        return _positive_int(self.JOB_SEARCH_ETA_MAX, 40) * 60

    @property
    def allowed_hosts(self) -> tuple[str, ...]:
        return tuple(
            host.strip().lower().rstrip(".") for host in self.ALLOWED_LINK_HOSTS.split(",") if host.strip()
        )


class LoggingSettings(_EnvBase):
    LOG_LEVEL: str = "INFO"


class StreamSettings(_EnvBase):
    model_config = SettingsConfigDict(
        env_file=_ENV_FILES, env_file_encoding="utf-8", extra="ignore",
        env_prefix="STREAM_",
    )

    ENABLED: bool = True
    EDIT_INTERVAL_SECONDS: float = 1.0
    MIN_CHARS_DELTA: int = 20


# --------------------------------------------------------------------------- #
# Cached accessors                                                             #
# --------------------------------------------------------------------------- #
@lru_cache
def get_telegram_settings() -> TelegramSettings:
    return TelegramSettings()


@lru_cache
def get_supervisor_settings() -> SupervisorSettings:
    return SupervisorSettings()


@lru_cache
def get_openrouter_settings() -> OpenRouterSettings:
    return OpenRouterSettings()


@lru_cache
def get_groq_settings() -> GroqSettings:
    return GroqSettings()


@lru_cache
def get_opencode_settings() -> OpencodeSettings:
    return OpencodeSettings()


@lru_cache
def get_logging_settings() -> LoggingSettings:
    return LoggingSettings()


@lru_cache
def get_stream_settings() -> StreamSettings:
    return StreamSettings()
