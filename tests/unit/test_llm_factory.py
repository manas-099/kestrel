"""Unit tests for the LLMChain factory built from settings."""

from __future__ import annotations

import pytest

from kestrel.config.settings import GroqSettings, OpenRouterSettings, SupervisorSettings
from kestrel.domain.exceptions import ConfigError
from kestrel.infrastructure.llm.llm_factory import LLMClientFactory
from kestrel.infrastructure.llm.groq_client import GroqFallbackClient
from kestrel.infrastructure.llm.openrouter_client import OpenRouterClient


def supervisor(chain: str = "openrouter,groq") -> SupervisorSettings:
    return SupervisorSettings(_env_file=None, CHAIN=chain)


def openrouter(key: str = "or-key", **overrides) -> OpenRouterSettings:
    return OpenRouterSettings(_env_file=None, API_KEY=key, MODEL_NAME="openrouter/free", **overrides)


def groq(key: str = "groq-key", **overrides) -> GroqSettings:
    return GroqSettings(
        _env_file=None,
        API_KEY=key,
        PRIMARY_MODEL="openai/gpt-oss-120b",
        FALLBACK_MODEL="openai/gpt-oss-20b",
        **overrides,
    )


def test_builds_both_backends_in_configured_order():
    chain = LLMClientFactory.build_supervisor_chain(supervisor(), openrouter(), groq())
    assert chain.role == "supervisor"
    assert chain.order == ["openrouter", "groq"]
    assert isinstance(chain.backends["openrouter"], OpenRouterClient)
    assert isinstance(chain.backends["groq"], GroqFallbackClient)
    assert chain.supports_structured == {"openrouter": False, "groq": True}


def test_respects_custom_chain_order():
    chain = LLMClientFactory.build_supervisor_chain(supervisor("groq,openrouter"), openrouter(), groq())
    assert chain.order == ["groq", "openrouter"]


def test_openrouter_structured_flag_comes_from_settings():
    chain = LLMClientFactory.build_supervisor_chain(
        supervisor(), openrouter(SUPPORTS_STRUCTURED_OUTPUT=True), groq()
    )
    assert chain.supports_structured["openrouter"] is True


def test_missing_openrouter_key_leaves_only_groq():
    chain = LLMClientFactory.build_supervisor_chain(supervisor(), openrouter(key=""), groq())
    assert chain.order == ["groq"]
    assert list(chain.backends) == ["groq"]


def test_missing_groq_key_leaves_only_openrouter():
    chain = LLMClientFactory.build_supervisor_chain(supervisor(), openrouter(), groq(key=""))
    assert chain.order == ["openrouter"]
    assert list(chain.backends) == ["openrouter"]


def test_whitespace_only_keys_are_treated_as_missing():
    with pytest.raises(ConfigError, match="No LLM backend available"):
        LLMClientFactory.build_supervisor_chain(supervisor(), openrouter(key="   "), groq(key=" \t "))


def test_no_backend_available_raises_config_error():
    with pytest.raises(ConfigError, match="No LLM backend available"):
        LLMClientFactory.build_supervisor_chain(supervisor(), openrouter(key=""), groq(key=""))


def test_unknown_backend_names_are_skipped():
    chain = LLMClientFactory.build_supervisor_chain(
        supervisor("nonexistent,groq"), openrouter(key=""), groq()
    )
    assert chain.order == ["groq"]


def test_only_unknown_backend_names_raise_config_error():
    with pytest.raises(ConfigError):
        LLMClientFactory.build_supervisor_chain(supervisor("nope"), openrouter(), groq())


def test_empty_chain_setting_raises_config_error():
    with pytest.raises(ConfigError):
        LLMClientFactory.build_supervisor_chain(supervisor(""), openrouter(), groq())
