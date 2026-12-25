"""Unit tests for the composition root's config validation (offline)."""

from __future__ import annotations

import pytest

import kestrel.main as main_module
from kestrel.config.settings import (
    GroqSettings,
    OpencodeSettings,
    OpenRouterSettings,
    SupervisorSettings,
    TelegramSettings,
)
from kestrel.domain.exceptions import ConfigError

VALID_TOKEN = "123456789:" + "A" * 35
VALID_OWNER = "987654321"


# --------------------------------------------------------------------------- #
# settings factories                                                             #
# --------------------------------------------------------------------------- #
def telegram(**overrides) -> TelegramSettings:
    base = dict(TELEGRAM_BOT_TOKEN=VALID_TOKEN, ALLOWED_USER_ID=VALID_OWNER)
    base.update(overrides)
    return TelegramSettings(_env_file=None, **base)


def opencode(**overrides) -> OpencodeSettings:
    base = dict(
        OPENCODE_CMD="opencode",
        OPENCODE_ATTACH="",
        RUN_TIMEOUT_MIN="60",
        SYSTEM_PROMPT_FILE="system_prompt.md",
        RUNS_DIR="runs",
        JOB_SEARCH_ETA_MIN="10",
        JOB_SEARCH_ETA_MAX="40",
        ALLOWED_LINK_HOSTS="gemini.google.com,g.co",
    )
    base.update(overrides)
    return OpencodeSettings(_env_file=None, **base)


def openrouter(**overrides) -> OpenRouterSettings:
    base = dict(API_KEY="or-key", MODEL_NAME="openrouter/free")
    base.update(overrides)
    return OpenRouterSettings(_env_file=None, **base)


def groq(**overrides) -> GroqSettings:
    base = dict(API_KEY="groq-key")
    base.update(overrides)
    return GroqSettings(_env_file=None, **base)


def supervisor(**overrides) -> SupervisorSettings:
    base = dict(CHAIN="openrouter,groq", HISTORY_TURNS=12, MAX_TOKENS=800, TEMPERATURE=0.2)
    base.update(overrides)
    return SupervisorSettings(_env_file=None, **base)


def wire(monkeypatch, tmp_path, *, env_exists: bool = True, which="/usr/bin/opencode", **settings):
    """Patch main's settings getters, project root and PATH lookup."""
    if env_exists:
        (tmp_path / ".env").write_text("", encoding="utf-8")
    values = dict(
        telegram=telegram(),
        supervisor=supervisor(),
        openrouter=openrouter(),
        groq=groq(),
        opencode=opencode(),
    )
    values.update(settings)
    monkeypatch.setattr(main_module, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(main_module, "get_telegram_settings", lambda: values["telegram"])
    monkeypatch.setattr(main_module, "get_supervisor_settings", lambda: values["supervisor"])
    monkeypatch.setattr(main_module, "get_openrouter_settings", lambda: values["openrouter"])
    monkeypatch.setattr(main_module, "get_groq_settings", lambda: values["groq"])
    monkeypatch.setattr(main_module, "get_opencode_settings", lambda: values["opencode"])
    which_calls: list[str] = []

    def fake_which(name):
        which_calls.append(name)
        return which

    monkeypatch.setattr(main_module.shutil, "which", fake_which)
    return which_calls


# --------------------------------------------------------------------------- #
# token regex                                                                    #
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize(
    "token",
    [
        VALID_TOKEN,
        "12345:" + "a" * 30,
        "1" * 20 + ":" + "A1_-" * 10,
    ],
)
def test_token_re_accepts_realistic_bot_tokens(token):
    assert main_module.TOKEN_RE.fullmatch(token) is not None


@pytest.mark.parametrize(
    "token",
    [
        "",
        "1234:" + "A" * 35,
        "123456789:" + "A" * 29,
        "abcdefghi:" + "A" * 35,
        "123456789",
        " 123456789:" + "A" * 35,
        VALID_TOKEN + " ",
    ],
)
def test_token_re_rejects_malformed_tokens(token):
    assert main_module.TOKEN_RE.fullmatch(token) is None


# --------------------------------------------------------------------------- #
# validate_config: happy path                                                    #
# --------------------------------------------------------------------------- #
def test_valid_config_returns_no_problems(monkeypatch, tmp_path):
    calls = wire(monkeypatch, tmp_path)
    assert main_module.validate_config() == []
    assert calls == ["opencode"]


def test_padded_owner_id_and_exact_eta_pair_are_valid(monkeypatch, tmp_path):
    wire(
        monkeypatch,
        tmp_path,
        telegram=telegram(ALLOWED_USER_ID=" 987654321 "),
        opencode=opencode(JOB_SEARCH_ETA_MIN="40", JOB_SEARCH_ETA_MAX="40", RUN_TIMEOUT_MIN=" 15 "),
    )
    assert main_module.validate_config() == []


# --------------------------------------------------------------------------- #
# validate_config: individual problems                                           #
# --------------------------------------------------------------------------- #
def test_missing_dotenv_is_reported(monkeypatch, tmp_path):
    wire(monkeypatch, tmp_path, env_exists=False)
    problems = main_module.validate_config()
    assert problems == [
        f".env not found in {tmp_path}. Copy .env.example to .env and fill it in."
    ]


@pytest.mark.parametrize(
    "token",
    ["", "   ", "not-a-token", "1234:" + "A" * 35, "123456789:" + "A" * 29, "abc123456:" + "A" * 35],
)
def test_malformed_token_is_reported(monkeypatch, tmp_path, token):
    wire(monkeypatch, tmp_path, telegram=telegram(TELEGRAM_BOT_TOKEN=token))
    problems = main_module.validate_config()
    assert len(problems) == 1
    assert "TELEGRAM_BOT_TOKEN is missing or malformed" in problems[0]


@pytest.mark.parametrize("user_id", ["", "   ", "abc", "12.5", "0", "-5", "123 456"])
def test_invalid_allowed_user_id_is_reported(monkeypatch, tmp_path, user_id):
    wire(monkeypatch, tmp_path, telegram=telegram(ALLOWED_USER_ID=user_id))
    problems = main_module.validate_config()
    assert problems == [
        "ALLOWED_USER_ID must be your numeric Telegram id (digits only), "
        f"but .env has {user_id.strip()!r}."
    ]


@pytest.mark.parametrize("raw_timeout", ["", "   ", "abc", "0", "-5", "2.5"])
def test_invalid_run_timeout_is_reported(monkeypatch, tmp_path, raw_timeout):
    wire(monkeypatch, tmp_path, opencode=opencode(RUN_TIMEOUT_MIN=raw_timeout))
    problems = main_module.validate_config()
    assert problems == [
        f"RUN_TIMEOUT_MIN must be a positive whole number, got {raw_timeout.strip()!r}."
    ]


@pytest.mark.parametrize(
    ("eta_min", "eta_max", "bad_labels"),
    [
        ("", "40", ["JOB_SEARCH_ETA_MIN"]),
        ("10", "abc", ["JOB_SEARCH_ETA_MAX"]),
        ("0", "0", ["JOB_SEARCH_ETA_MIN", "JOB_SEARCH_ETA_MAX"]),
        ("-1", "2.5", ["JOB_SEARCH_ETA_MIN", "JOB_SEARCH_ETA_MAX"]),
        ("  ", "   ", ["JOB_SEARCH_ETA_MIN", "JOB_SEARCH_ETA_MAX"]),
    ],
)
def test_invalid_eta_values_are_reported_per_label(monkeypatch, tmp_path, eta_min, eta_max, bad_labels):
    wire(monkeypatch, tmp_path, opencode=opencode(JOB_SEARCH_ETA_MIN=eta_min, JOB_SEARCH_ETA_MAX=eta_max))
    problems = main_module.validate_config()
    assert len(problems) == len(bad_labels)
    for problem, label in zip(problems, bad_labels):
        assert problem.startswith(f"{label} must be a positive whole number of minutes, got ")


def test_eta_min_greater_than_eta_max_is_reported(monkeypatch, tmp_path):
    wire(monkeypatch, tmp_path, opencode=opencode(JOB_SEARCH_ETA_MIN="50", JOB_SEARCH_ETA_MAX="40"))
    problems = main_module.validate_config()
    assert problems == ["JOB_SEARCH_ETA_MIN must not be greater than JOB_SEARCH_ETA_MAX."]


def test_inverted_eta_is_not_double_reported_when_one_value_is_invalid(monkeypatch, tmp_path):
    wire(monkeypatch, tmp_path, opencode=opencode(JOB_SEARCH_ETA_MIN="abc", JOB_SEARCH_ETA_MAX="40"))
    problems = main_module.validate_config()
    assert len(problems) == 1
    assert "JOB_SEARCH_ETA_MIN must be a positive whole number" in problems[0]


def test_missing_opencode_binary_is_reported(monkeypatch, tmp_path):
    calls = wire(monkeypatch, tmp_path, which=None)
    problems = main_module.validate_config()
    assert problems == [
        "'opencode' was not found on PATH. Install OpenCode, or set "
        "OPENCODE_CMD in .env to its full path."
    ]
    assert calls == ["opencode"]


def test_missing_custom_opencode_command_uses_its_name(monkeypatch, tmp_path):
    calls = wire(
        monkeypatch, tmp_path, which=None, opencode=opencode(OPENCODE_CMD="my-opencode")
    )
    problems = main_module.validate_config()
    assert len(problems) == 1
    assert problems[0].startswith("'my-opencode' was not found on PATH.")
    assert calls == ["my-opencode"]


@pytest.mark.parametrize(
    ("or_key", "groq_key", "expect_problem"),
    [
        ("", "", True),
        ("   ", "\t", True),
        ("or-key", "", False),
        ("", "groq-key", False),
        ("or-key", "groq-key", False),
    ],
)
def test_at_least_one_supervisor_llm_key_is_required(monkeypatch, tmp_path, or_key, groq_key, expect_problem):
    wire(
        monkeypatch,
        tmp_path,
        openrouter=openrouter(API_KEY=or_key),
        groq=groq(API_KEY=groq_key),
    )
    problems = main_module.validate_config()
    if expect_problem:
        assert problems == [
            "No supervisor LLM key found. Set OPENROUTER_API_KEY and/or GROQ_API_KEY in .env."
        ]
    else:
        assert problems == []


def test_every_problem_is_collected_in_one_pass(monkeypatch, tmp_path):
    wire(
        monkeypatch,
        tmp_path,
        env_exists=False,
        which=None,
        telegram=telegram(TELEGRAM_BOT_TOKEN="", ALLOWED_USER_ID="abc"),
        opencode=opencode(
            RUN_TIMEOUT_MIN="x",
            JOB_SEARCH_ETA_MIN="x",
            JOB_SEARCH_ETA_MAX="y",
        ),
        openrouter=openrouter(API_KEY=""),
        groq=groq(API_KEY=""),
    )

    problems = main_module.validate_config()

    assert len(problems) == 8
    joined = "\n".join(problems)
    for needle in (
        ".env not found",
        "TELEGRAM_BOT_TOKEN",
        "ALLOWED_USER_ID",
        "RUN_TIMEOUT_MIN",
        "JOB_SEARCH_ETA_MIN",
        "JOB_SEARCH_ETA_MAX",
        "was not found on PATH",
        "No supervisor LLM key found",
    ):
        assert needle in joined


# --------------------------------------------------------------------------- #
# build_runtime: fails fast with no usable LLM backend                           #
# --------------------------------------------------------------------------- #
def test_build_runtime_raises_config_error_when_no_llm_key_is_configured(monkeypatch, tmp_path):
    wire(
        monkeypatch,
        tmp_path,
        openrouter=openrouter(API_KEY=""),
        groq=groq(API_KEY="   "),
    )
    with pytest.raises(ConfigError, match="No LLM backend available"):
        main_module.build_runtime()
