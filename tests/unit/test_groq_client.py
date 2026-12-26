"""Unit tests for the Groq client adapters (no network; fake SDK objects)."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

import kestrel.infrastructure.llm.groq_client as groq_module
from kestrel.config.settings import GroqSettings
from kestrel.domain.exceptions import LLMClientError
from kestrel.infrastructure.llm.groq_client import (
    GroqFallbackClient,
    GroqLLMClient,
    _ensure_strict_schema,
)
from tests.helpers import FakeLLM

TURNS = []


# --------------------------------------------------------------------------- #
# Strict schema helper                                                         #
# --------------------------------------------------------------------------- #
def test_ensure_strict_schema_adds_additional_properties_and_required_recursively():
    schema = {
        "type": "json_schema",
        "json_schema": {
            "name": "decision",
            "schema": {
                "type": "object",
                "properties": {
                    "action": {"type": "string"},
                    "items": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {"id": {"type": "string"}},
                        },
                    },
                    "nested": {
                        "type": "object",
                        "properties": {"flag": {"type": "boolean"}},
                        "additionalProperties": True,
                        "required": ["flag"],
                    },
                },
            },
        },
    }

    out = _ensure_strict_schema(schema)
    root = out["json_schema"]["schema"]

    assert root["additionalProperties"] is False
    assert root["required"] == ["action", "items", "nested"]
    array_items = root["properties"]["items"]["items"]
    assert array_items["additionalProperties"] is False
    assert array_items["required"] == ["id"]
    # setdefault never overrides an explicit setting already in the schema
    assert root["properties"]["nested"]["additionalProperties"] is True
    assert root["properties"]["nested"]["required"] == ["flag"]

    # The caller's dict is never mutated.
    assert "additionalProperties" not in schema["json_schema"]["schema"]
    assert "required" not in schema["json_schema"]["schema"]


# --------------------------------------------------------------------------- #
# GroqLLMClient (single model wrapper)                                         #
# --------------------------------------------------------------------------- #
class FakeCompletions:
    def __init__(self, response=None, error: BaseException | None = None):
        self.response = response
        self.error = error
        self.calls: list[dict] = []

    def create(self, **kwargs):
        self.calls.append(kwargs)
        if self.error is not None:
            raise self.error
        return self.response


def make_client(model: str, *, content="hi from groq", finish_reason="stop", error=None):
    completions = FakeCompletions(
        response=SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=content), finish_reason=finish_reason)]
        ),
        error=error,
    )
    client = object.__new__(GroqLLMClient)
    client.model = model
    client.timeout = 12
    client.client = SimpleNamespace(chat=SimpleNamespace(completions=completions))
    return client, completions


def test_groq_client_returns_content_and_sends_messages():
    from kestrel.domain.models import ChatMessage

    client, completions = make_client("llama-3.3-70b-versatile")
    turns = [ChatMessage(role="user", content="hello"), ChatMessage(role="assistant", content="hi")]
    result = client.chat("system prompt", turns, None, max_tokens=222, temperature=0.4)

    assert result == "hi from groq"
    assert len(completions.calls) == 1
    call = completions.calls[0]
    assert call["model"] == "llama-3.3-70b-versatile"
    assert call["messages"] == [
        {"role": "system", "content": "system prompt"},
        {"role": "user", "content": "hello"},
        {"role": "assistant", "content": "hi"},
    ]
    assert call["max_tokens"] == 222
    assert call["temperature"] == 0.4
    assert call["timeout"] == 12
    assert "reasoning_effort" not in call
    assert "response_format" not in call


@pytest.mark.parametrize("model", ["openai/gpt-oss-120b", "openai/gpt-oss-20b", "vendor/gpt-oss-mini"])
def test_groq_client_sets_low_reasoning_effort_for_gpt_oss_models(model):
    client, completions = make_client(model)
    client.chat("system", TURNS)
    assert completions.calls[0]["reasoning_effort"] == "low"


def test_groq_client_strictifies_response_format_without_mutating_caller_schema():
    client, completions = make_client("llama-3.3-70b-versatile")
    response_format = {
        "type": "json_schema",
        "json_schema": {
            "name": "decision",
            "schema": {"type": "object", "properties": {"action": {"type": "string"}}},
        },
    }
    client.chat("system", TURNS, response_format=response_format)
    sent = completions.calls[0]["response_format"]
    assert sent["json_schema"]["schema"]["additionalProperties"] is False
    assert sent["json_schema"]["schema"]["required"] == ["action"]
    assert "additionalProperties" not in response_format["json_schema"]["schema"]


@pytest.mark.parametrize("bad_content", ["", "   ", None])
def test_groq_client_empty_content_raises_client_error(bad_content):
    client, _ = make_client("llama-3.3-70b-versatile", content=bad_content, finish_reason="length")
    with pytest.raises(LLMClientError, match="finish_reason=length"):
        client.chat("system", TURNS)


def test_groq_client_propagates_unexpected_sdk_errors():
    client, _ = make_client("llama-3.3-70b-versatile", error=RuntimeError("sdk exploded"))
    with pytest.raises(RuntimeError, match="sdk exploded"):
        client.chat("system", TURNS)


# --------------------------------------------------------------------------- #
# GroqFallbackClient (primary model retried, then fallback model)              #
# --------------------------------------------------------------------------- #
def make_fallback_client(primary: FakeLLM, fallback: FakeLLM, *, max_retries: int = 2, delay: float = 0.0):
    settings = GroqSettings(
        _env_file=None,
        API_KEY="groq-key",
        PRIMARY_MODEL="primary-model",
        FALLBACK_MODEL="fallback-model",
        MAX_RETRIES_PER_MODEL=max_retries,
        RETRY_DELAY_SECONDS=delay,
    )
    client = object.__new__(GroqFallbackClient)
    client.settings = settings
    client.primary = primary
    client.fallback = fallback
    return client


def test_fallback_client_uses_primary_when_it_succeeds():
    primary = FakeLLM(["primary reply"])
    fallback = FakeLLM(["fallback reply"])
    client = make_fallback_client(primary, fallback)
    assert client.chat("system", TURNS, None, 111, 0.5) == "primary reply"
    assert len(primary.calls) == 1
    assert fallback.calls == []
    assert primary.calls[0]["max_tokens"] == 111
    assert primary.calls[0]["temperature"] == 0.5


def test_fallback_client_retries_primary_before_switching():
    primary = FakeLLM([RuntimeError("transient 1"), "primary reply on retry"])
    fallback = FakeLLM(["fallback reply"])
    client = make_fallback_client(primary, fallback, max_retries=2)
    assert client.chat("system", TURNS) == "primary reply on retry"
    assert len(primary.calls) == 2
    assert fallback.calls == []


def test_fallback_client_switches_to_fallback_after_primary_exhausted():
    primary = FakeLLM([RuntimeError("down 1"), RuntimeError("down 2"), RuntimeError("never used")])
    fallback = FakeLLM(["fallback reply"])
    client = make_fallback_client(primary, fallback, max_retries=2)
    assert client.chat("system", TURNS, None, 321, 0.1) == "fallback reply"
    assert len(primary.calls) == 2
    assert len(fallback.calls) == 1


# --------------------------------------------------------------------------- #
# Streaming                                                                    #
# --------------------------------------------------------------------------- #
def make_stream_chunk(content: str | None):
    return SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content=content))])


def test_groq_stream_yields_tokens_and_skips_empty_deltas():
    chunks = [make_stream_chunk(None), make_stream_chunk("a"), make_stream_chunk(""), make_stream_chunk("b")]
    completions = FakeCompletions(response=iter(chunks))
    client = object.__new__(GroqLLMClient)
    client.model = "openai/gpt-oss-120b"
    client.timeout = 10
    client.client = SimpleNamespace(chat=SimpleNamespace(completions=completions))

    got = list(client.stream_chat("sys", TURNS))
    assert got == ["a", "b"]
    assert completions.calls[0]["stream"] is True
    assert completions.calls[0]["reasoning_effort"] == "low"


def test_groq_fallback_stream_uses_fallback_only_before_first_token(monkeypatch):
    monkeypatch.setattr(groq_module.time, "sleep", lambda _: None)
    primary = FakeLLM([RuntimeError("p1"), RuntimeError("p2")])
    fallback = FakeLLM(["fb-reply"], chunk_size=3)
    settings = GroqSettings(
        _env_file=None,
        API_KEY="k",
        PRIMARY_MODEL="p",
        FALLBACK_MODEL="f",
        MAX_RETRIES_PER_MODEL=2,
        RETRY_DELAY_SECONDS=0.0,
    )
    client = GroqFallbackClient(settings)
    client.primary = primary
    client.fallback = fallback

    assert list(client.stream_chat("sys", TURNS)) == ["fb-", "rep", "ly"]

    # Mid-stream failure on primary must NOT switch to fallback
    primary_mid = FakeLLM(["abcdef"], chunk_size=2, fail_after_chunks=1)
    fallback_mid = FakeLLM(["unused"])
    client.primary = primary_mid
    client.fallback = fallback_mid
    gen = client.stream_chat("sys", TURNS)
    assert next(gen) == "ab"
    with pytest.raises(LLMClientError, match="Primary died mid-stream"):
        next(gen)
    assert fallback_mid.calls == []
    assert fallback.calls[0]["max_tokens"] == 321
    assert fallback.calls[0]["temperature"] == 0.1


def test_fallback_client_single_retry_switches_immediately():
    primary = FakeLLM([RuntimeError("down")])
    fallback = FakeLLM(["fallback reply"])
    client = make_fallback_client(primary, fallback, max_retries=1)
    assert client.chat("system", TURNS) == "fallback reply"
    assert len(primary.calls) == 1
    assert len(fallback.calls) == 1


def test_fallback_client_retry_delay_between_primary_attempts(monkeypatch):
    sleeps: list[float] = []
    monkeypatch.setattr(groq_module.time, "sleep", lambda seconds: sleeps.append(seconds))
    primary = FakeLLM([RuntimeError("down 1"), RuntimeError("down 2")])
    fallback = FakeLLM(["fallback reply"])
    client = make_fallback_client(primary, fallback, max_retries=2, delay=2.5)
    assert client.chat("system", TURNS) == "fallback reply"
    assert sleeps == [2.5]


def test_fallback_client_raises_when_both_models_fail():
    primary = FakeLLM([RuntimeError("primary down 1"), RuntimeError("primary down 2")])
    fallback = FakeLLM([RuntimeError("fallback down")])
    client = make_fallback_client(primary, fallback, max_retries=2)
    with pytest.raises(LLMClientError) as excinfo:
        client.chat("system", TURNS)
    message = str(excinfo.value)
    assert "primary-model" in message
    assert "fallback-model" in message
    assert "primary down 2" in message
    assert "fallback down" in message
    assert len(primary.calls) == 2
    assert len(fallback.calls) == 1


# --------------------------------------------------------------------------- #
# Streaming                                                                    #
# --------------------------------------------------------------------------- #
def make_stream_chunk(content: str | None):
    return SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content=content))])


def test_groq_stream_yields_tokens_and_skips_empty_deltas():
    chunks = [make_stream_chunk(None), make_stream_chunk("a"), make_stream_chunk(""), make_stream_chunk("b")]
    completions = FakeCompletions(response=iter(chunks))
    client = object.__new__(GroqLLMClient)
    client.model = "openai/gpt-oss-120b"
    client.timeout = 10
    client.client = SimpleNamespace(chat=SimpleNamespace(completions=completions))

    got = list(client.stream_chat("sys", TURNS))
    assert got == ["a", "b"]
    assert completions.calls[0]["stream"] is True
    assert completions.calls[0]["reasoning_effort"] == "low"


def test_groq_fallback_stream_uses_fallback_only_before_first_token(monkeypatch):
    monkeypatch.setattr(groq_module.time, "sleep", lambda _: None)
    primary = FakeLLM([RuntimeError("p1"), RuntimeError("p2")])
    fallback = FakeLLM(["fb-reply"], chunk_size=3)
    settings = GroqSettings(
        _env_file=None,
        API_KEY="k",
        PRIMARY_MODEL="p",
        FALLBACK_MODEL="f",
        MAX_RETRIES_PER_MODEL=2,
        RETRY_DELAY_SECONDS=0.0,
    )
    client = GroqFallbackClient(settings)
    client.primary = primary
    client.fallback = fallback

    assert list(client.stream_chat("sys", TURNS)) == ["fb-", "rep", "ly"]

    # Mid-stream failure on primary must NOT switch to fallback
    primary_mid = FakeLLM(["abcdef"], chunk_size=2, fail_after_chunks=1)
    fallback_mid = FakeLLM(["unused"])
    client.primary = primary_mid
    client.fallback = fallback_mid
    gen = client.stream_chat("sys", TURNS)
    assert next(gen) == "ab"
    with pytest.raises(LLMClientError, match="Primary died mid-stream"):
        next(gen)
    assert fallback_mid.calls == []
