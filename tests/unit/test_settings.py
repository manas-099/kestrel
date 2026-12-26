"""Unit tests for the typed settings and computed properties."""

from __future__ import annotations

import pytest

from kestrel.config.settings import (
    GroqSettings,
    LoggingSettings,
    OpencodeSettings,
    OpenRouterSettings,
    StreamSettings,
    SupervisorSettings,
    TelegramSettings,
    get_groq_settings,
    get_logging_settings,
    get_opencode_settings,
    get_openrouter_settings,
    get_stream_settings,
    get_supervisor_settings,
    get_telegram_settings,
)


def opencode(**overrides) -> OpencodeSettings:
    base = dict(
        RUN_TIMEOUT_MIN="60",
        JOB_SEARCH_ETA_MIN="10",
        JOB_SEARCH_ETA_MAX="40",
        ALLOWED_LINK_HOSTS="gemini.google.com,g.co,docs.google.com",
    )
    base.update(overrides)
    return OpencodeSettings(_env_file=None, **base)


# --------------------------------------------------------------------------- #
# OpencodeSettings computed properties                                         #
# --------------------------------------------------------------------------- #
def test_opencode_timeouts_and_etas_convert_minutes_to_seconds():
    settings = opencode(RUN_TIMEOUT_MIN="5", JOB_SEARCH_ETA_MIN="7", JOB_SEARCH_ETA_MAX="25")
    assert settings.timeout_seconds == 300
    assert settings.eta_min_seconds == 420
    assert settings.eta_max_seconds == 1500


@pytest.mark.parametrize("bad", ["", "abc", "0", "-5", "2.5", "  "])
def test_opencode_invalid_timeout_falls_back_to_sixty_minutes(bad):
    assert opencode(RUN_TIMEOUT_MIN=bad).timeout_seconds == 3600


@pytest.mark.parametrize("bad", ["", "abc", "0", "-1", "1.5"])
def test_opencode_invalid_eta_falls_back_to_defaults(bad):
    settings = opencode(JOB_SEARCH_ETA_MIN=bad, JOB_SEARCH_ETA_MAX=bad)
    assert settings.eta_min_seconds == 600
    assert settings.eta_max_seconds == 2400


def test_opencode_timeout_is_stripped():
    assert opencode(RUN_TIMEOUT_MIN=" 15 ").timeout_seconds == 900


def test_opencode_allowed_hosts_are_normalized():
    settings = opencode(ALLOWED_LINK_HOSTS=" Gemini.Google.com , g.co. ,, DOCS.google.com ")
    assert settings.allowed_hosts == ("gemini.google.com", "g.co", "docs.google.com")


def test_opencode_allowed_hosts_empty_setting():
    assert opencode(ALLOWED_LINK_HOSTS=" , ").allowed_hosts == ()


def test_opencode_defaults():
    settings = OpencodeSettings(_env_file=None)
    # Explicit defaults on the class are stable regardless of OS environment for
    # these particular keys in a normal dev shell; assert the documented values.
    assert settings.SYSTEM_PROMPT_FILE == "system_prompt.md"
    assert settings.RUNS_DIR == "runs"
    assert settings.OPENCODE_CMD == "opencode"


# --------------------------------------------------------------------------- #
# SupervisorSettings                                                           #
# --------------------------------------------------------------------------- #
def test_supervisor_chain_order_parsing():
    settings = SupervisorSettings(_env_file=None, CHAIN=" Groq , OPENROUTER ,, ")
    assert settings.chain_order == ["groq", "openrouter"]


def test_supervisor_default_chain_is_openrouter_then_groq():
    settings = SupervisorSettings(_env_file=None)
    assert settings.chain_order == ["openrouter", "groq"]


def test_supervisor_empty_chain_gives_empty_order():
    assert SupervisorSettings(_env_file=None, CHAIN="").chain_order == []


def test_supervisor_numeric_and_float_defaults():
    settings = SupervisorSettings(_env_file=None)
    assert settings.HISTORY_TURNS == 12
    assert settings.MAX_TOKENS == 800
    assert settings.TEMPERATURE == pytest.approx(0.2)


# --------------------------------------------------------------------------- #
# TelegramSettings                                                             #
# --------------------------------------------------------------------------- #
def test_telegram_allowed_user_id_is_an_int():
    settings = TelegramSettings(_env_file=None, ALLOWED_USER_ID=" 6585494613 ")
    assert settings.allowed_user_id == 6585494613


@pytest.mark.parametrize("bad", ["", "abc", "12.5", " "])
def test_telegram_invalid_allowed_user_id_raises_value_error(bad):
    settings = TelegramSettings(_env_file=None, ALLOWED_USER_ID=bad)
    with pytest.raises(ValueError):
        _ = settings.allowed_user_id


# --------------------------------------------------------------------------- #
# Provider defaults                                                            #
# --------------------------------------------------------------------------- #
def test_openrouter_defaults():
    settings = OpenRouterSettings(_env_file=None, API_KEY="k")
    assert settings.MODEL_NAME == "openrouter/free"
    assert settings.API_URL == "https://openrouter.ai/api/v1/chat/completions"
    assert settings.TIMEOUT_SECONDS == 30
    assert settings.MAX_RETRIES == 2
    assert settings.SUPPORTS_STRUCTURED_OUTPUT is False


def test_groq_defaults():
    settings = GroqSettings(_env_file=None, API_KEY="k")
    assert settings.PRIMARY_MODEL == "openai/gpt-oss-120b"
    assert settings.FALLBACK_MODEL == "openai/gpt-oss-20b"
    assert settings.TIMEOUT_SECONDS == 30
    assert settings.MAX_RETRIES_PER_MODEL == 2
    assert settings.RETRY_DELAY_SECONDS == pytest.approx(3.0)


def test_logging_settings_default():
    assert LoggingSettings(_env_file=None).LOG_LEVEL == "INFO"


# --------------------------------------------------------------------------- #
# Environment variables (with prefixes)                                        #
# --------------------------------------------------------------------------- #
def test_groq_env_prefix_is_applied(monkeypatch):
    monkeypatch.setenv("GROQ_FALLBACK_MODEL", "env-fallback-model")
    monkeypatch.setenv("FALLBACK_MODEL", "unprefixed-must-be-ignored")
    assert GroqSettings(_env_file=None).FALLBACK_MODEL == "env-fallback-model"


def test_explicit_kwargs_override_environment(monkeypatch):
    monkeypatch.setenv("GROQ_FALLBACK_MODEL", "env-fallback-model")
    settings = GroqSettings(_env_file=None, FALLBACK_MODEL="kwarg-model")
    assert settings.FALLBACK_MODEL == "kwarg-model"


def test_openrouter_env_bool_and_string(monkeypatch):
    monkeypatch.setenv("OPENROUTER_SUPPORTS_STRUCTURED_OUTPUT", "true")
    monkeypatch.setenv("OPENROUTER_MODEL_NAME", "some/model:free")
    settings = OpenRouterSettings(_env_file=None)
    assert settings.SUPPORTS_STRUCTURED_OUTPUT is True
    assert settings.MODEL_NAME == "some/model:free"


def test_supervisor_env_numbers_are_parsed(monkeypatch):
    monkeypatch.setenv("SUPERVISOR_HISTORY_TURNS", "5")
    monkeypatch.setenv("SUPERVISOR_TEMPERATURE", "0.7")
    monkeypatch.setenv("SUPERVISOR_CHAIN", "GROQ")
    settings = SupervisorSettings(_env_file=None)
    assert settings.HISTORY_TURNS == 5
    assert settings.TEMPERATURE == pytest.approx(0.7)
    assert settings.chain_order == ["groq"]


# --------------------------------------------------------------------------- #
# Cached accessors                                                             #
# --------------------------------------------------------------------------- #
def test_cached_accessors_return_the_same_instance():
    assert get_telegram_settings() is get_telegram_settings()
    assert get_supervisor_settings() is get_supervisor_settings()
    assert get_openrouter_settings() is get_openrouter_settings()
    assert get_groq_settings() is get_groq_settings()
    assert get_opencode_settings() is get_opencode_settings()
    assert get_logging_settings() is get_logging_settings()
    assert get_stream_settings() is get_stream_settings()


def test_stream_settings_defaults():
    settings = StreamSettings(_env_file=None)
    assert settings.ENABLED is True
    assert settings.EDIT_INTERVAL_SECONDS == pytest.approx(1.0)
    assert settings.MIN_CHARS_DELTA == 20


def test_validate_config_rejects_bad_stream_settings(monkeypatch, tmp_path):
    import kestrel.main as main_module

    (tmp_path / ".env").write_text("", encoding="utf-8")
    monkeypatch.setattr(main_module, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(
        main_module,
        "get_telegram_settings",
        lambda: TelegramSettings(_env_file=None, TELEGRAM_BOT_TOKEN="123456:ABCDEFGHIJKLMNOPQRSTUVWXYZ123456", ALLOWED_USER_ID="123"),
    )
    monkeypatch.setattr(main_module, "get_opencode_settings", lambda: OpencodeSettings(_env_file=None))
    monkeypatch.setattr(main_module.shutil, "which", lambda _cmd: "opencode")
    monkeypatch.setattr(main_module, "get_openrouter_settings", lambda: OpenRouterSettings(_env_file=None, API_KEY="k"))
    monkeypatch.setattr(main_module, "get_groq_settings", lambda: GroqSettings(_env_file=None))
    monkeypatch.setattr(
        main_module,
        "get_stream_settings",
        lambda: StreamSettings(_env_file=None, EDIT_INTERVAL_SECONDS=0.2, MIN_CHARS_DELTA=0),
    )

    problems = main_module.validate_config()
    assert any("STREAM_EDIT_INTERVAL_SECONDS" in p for p in problems)
    assert any("STREAM_MIN_CHARS_DELTA" in p for p in problems)
