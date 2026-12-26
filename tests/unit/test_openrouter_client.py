"""Unit tests for OpenRouterClient using a fake `requests.post`."""

from __future__ import annotations

import pytest
import requests

import kestrel.infrastructure.llm.openrouter_client as openrouter_module
from kestrel.config.settings import OpenRouterSettings
from kestrel.domain.exceptions import LLMClientError
from kestrel.domain.models import ChatMessage
from kestrel.infrastructure.llm.openrouter_client import OpenRouterClient

SUCCESS_PAYLOAD = {"choices": [{"message": {"content": "hello from openrouter"}}]}
TURNS = [
    ChatMessage(role="user", content="hi"),
    ChatMessage(role="assistant", content="hello"),
    ChatMessage(role="user", content="again"),
]


class FakeResponse:
    def __init__(self, *, status_code: int = 200, payload=None, text: str = ""):
        self.status_code = status_code
        self._payload = payload
        self.text = text

    def json(self):
        if isinstance(self._payload, BaseException):
            raise self._payload
        return self._payload


def make_settings(**overrides) -> OpenRouterSettings:
    base = dict(
        API_KEY="or-test-key",
        MODEL_NAME="openrouter/free",
        API_URL="https://openrouter.test/api/v1/chat/completions",
        TIMEOUT_SECONDS=7,
        MAX_RETRIES=2,
        RETRY_DELAY_SECONDS=0.0,
        SUPPORTS_STRUCTURED_OUTPUT=False,
    )
    base.update(overrides)
    return OpenRouterSettings(_env_file=None, **base)


def install_post(monkeypatch, *scripted):
    """Replace requests.post with a script that replays responses/exceptions."""
    calls: list[dict] = []
    queue = list(scripted)

    def fake_post(url, *, headers=None, json=None, timeout=None):
        calls.append({"url": url, "headers": headers, "json": json, "timeout": timeout})
        if not queue:
            raise AssertionError("requests.post called more times than scripted")
        item = queue.pop(0)
        if isinstance(item, BaseException):
            raise item
        return item

    monkeypatch.setattr(openrouter_module.requests, "post", fake_post)
    monkeypatch.setattr(openrouter_module.time, "sleep", lambda _seconds: None)
    return calls


def test_successful_chat_builds_request_and_returns_content(monkeypatch):
    calls = install_post(monkeypatch, FakeResponse(payload=SUCCESS_PAYLOAD))
    client = OpenRouterClient(make_settings())

    result = client.chat("system prompt", TURNS, max_tokens=123, temperature=0.3)

    assert result == "hello from openrouter"
    assert len(calls) == 1
    call = calls[0]
    assert call["url"] == "https://openrouter.test/api/v1/chat/completions"
    assert call["timeout"] == 7
    assert call["headers"] == {
        "Content-Type": "application/json",
        "Authorization": "Bearer or-test-key",
    }
    payload = call["json"]
    assert payload["model"] == "openrouter/free"
    assert payload["max_tokens"] == 123
    assert payload["temperature"] == 0.3
    assert summary(payload["messages"][0]) == {"role": "system", "content": "system prompt"}
    assert call["json"]["messages"] == [
        {"role": "system", "content": "system prompt"},
        {"role": "user", "content": "hi"},
        {"role": "assistant", "content": "hello"},
        {"role": "user", "content": "again"},
    ]
    assert "response_format" not in payload


def test_response_format_is_forwarded_when_given(monkeypatch):
    calls = install_post(monkeypatch, FakeResponse(payload=SUCCESS_PAYLOAD))
    client = OpenRouterClient(make_settings())
    fmt = {"type": "json_object"}
    client.chat("system", TURNS, response_format=fmt)
    assert calls[0]["json"]["response_format"] == fmt


def test_server_error_retries_then_succeeds(monkeypatch):
    calls = install_post(
        monkeypatch,
        FakeResponse(status_code=503, text="upstream unavailable"),
        FakeResponse(payload=SUCCESS_PAYLOAD),
    )
    client = OpenRouterClient(make_settings())
    assert client.chat("system", TURNS) == "hello from openrouter"
    assert len(calls) == 2


def test_retry_sleeps_between_attempts(monkeypatch):
    sleeps: list[float] = []
    calls = install_post(
        monkeypatch,
        FakeResponse(status_code=503, text="down"),
        FakeResponse(payload=SUCCESS_PAYLOAD),
    )
    monkeypatch.setattr(openrouter_module.time, "sleep", lambda seconds: sleeps.append(seconds))
    client = OpenRouterClient(make_settings(RETRY_DELAY_SECONDS=1.5))
    assert client.chat("system", TURNS) == "hello from openrouter"
    assert len(calls) == 2
    assert sleeps == [1.5]


def test_client_error_is_not_retried(monkeypatch):
    calls = install_post(
        monkeypatch,
        FakeResponse(status_code=400, text="invalid model or key"),
        FakeResponse(payload=SUCCESS_PAYLOAD),
    )
    client = OpenRouterClient(make_settings())
    with pytest.raises(LLMClientError, match="http_400"):
        client.chat("system", TURNS)
    assert len(calls) == 1


def test_not_found_model_is_not_retried(monkeypatch):
    calls = install_post(
        monkeypatch,
        FakeResponse(status_code=404, text="model no longer available"),
        FakeResponse(payload=SUCCESS_PAYLOAD),
    )
    client = OpenRouterClient(make_settings())
    with pytest.raises(LLMClientError) as excinfo:
        client.chat("system", TURNS)
    assert "http_404" in str(excinfo.value)
    assert "model no longer available" in str(excinfo.value)
    assert len(calls) == 1


def test_long_error_body_is_truncated_to_300_chars(monkeypatch):
    install_post(
        monkeypatch,
        FakeResponse(status_code=500, text="x" * 500),
    )
    client = OpenRouterClient(make_settings(MAX_RETRIES=1))
    with pytest.raises(LLMClientError) as excinfo:
        client.chat("system", TURNS)
    message = str(excinfo.value)
    assert "x" * 300 in message
    assert "x" * 301 not in message


def test_network_error_is_retried_then_succeeds(monkeypatch):
    calls = install_post(
        monkeypatch,
        requests.exceptions.ConnectionError("connection refused"),
        FakeResponse(payload=SUCCESS_PAYLOAD),
    )
    client = OpenRouterClient(make_settings())
    assert client.chat("system", TURNS) == "hello from openrouter"
    assert len(calls) == 2


def test_network_errors_exhaust_retries(monkeypatch):
    calls = install_post(
        monkeypatch,
        requests.exceptions.Timeout("timed out"),
        requests.exceptions.Timeout("timed out again"),
    )
    client = OpenRouterClient(make_settings())
    with pytest.raises(LLMClientError, match="request_failed"):
        client.chat("system", TURNS)
    assert len(calls) == 2


def test_invalid_json_body_is_retried_as_unexpected_shape(monkeypatch):
    calls = install_post(
        monkeypatch,
        FakeResponse(payload=ValueError("not json")),
        FakeResponse(payload=SUCCESS_PAYLOAD),
    )
    client = OpenRouterClient(make_settings())
    assert client.chat("system", TURNS) == "hello from openrouter"
    assert len(calls) == 2


def test_missing_choices_is_retried_then_succeeds(monkeypatch):
    calls = install_post(
        monkeypatch,
        FakeResponse(payload={"choices": []}),
        FakeResponse(payload=SUCCESS_PAYLOAD),
    )
    client = OpenRouterClient(make_settings())
    assert client.chat("system", TURNS) == "hello from openrouter"
    assert len(calls) == 2


def test_null_choices_is_retried_then_succeeds(monkeypatch):
    calls = install_post(
        monkeypatch,
        FakeResponse(payload={"choices": None}),
        FakeResponse(payload=SUCCESS_PAYLOAD),
    )
    client = OpenRouterClient(make_settings())
    assert client.chat("system", TURNS) == "hello from openrouter"
    assert len(calls) == 2


def test_missing_content_key_is_retried_then_succeeds(monkeypatch):
    calls = install_post(
        monkeypatch,
        FakeResponse(payload={"choices": [{"message": {}}]}),
        FakeResponse(payload=SUCCESS_PAYLOAD),
    )
    client = OpenRouterClient(make_settings())
    assert client.chat("system", TURNS) == "hello from openrouter"
    assert len(calls) == 2


@pytest.mark.parametrize("bad_content", ["", "   ", None])
def test_empty_content_exhausts_retries_and_reports_empty_content(monkeypatch, bad_content):
    calls = install_post(
        monkeypatch,
        FakeResponse(payload={"choices": [{"message": {"content": bad_content}}]}),
        FakeResponse(payload={"choices": [{"message": {"content": bad_content}}]}),
    )
    client = OpenRouterClient(make_settings())
    with pytest.raises(LLMClientError, match="empty_content"):
        client.chat("system", TURNS)
    assert len(calls) == 2


def test_single_attempt_setting_stops_after_one_failure(monkeypatch):
    calls = install_post(
        monkeypatch,
        FakeResponse(status_code=503, text="down"),
        FakeResponse(payload=SUCCESS_PAYLOAD),
    )
    client = OpenRouterClient(make_settings(MAX_RETRIES=1))
    with pytest.raises(LLMClientError, match="http_503"):
        client.chat("system", TURNS)
    assert len(calls) == 1


def summary(message: dict) -> dict:
    return {"role": message["role"], "content": message["content"]}


# --------------------------------------------------------------------------- #
# Streaming                                                                    #
# --------------------------------------------------------------------------- #
class FakeStreamResponse:
    def __init__(self, lines=(), *, status_code: int = 200, text: str = "", error_mid_stream: BaseException | None = None):
        self.status_code = status_code
        self._lines = list(lines)
        self.text = text
        self.encoding = "utf-8"
        self._error_mid_stream = error_mid_stream

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        return False

    def iter_lines(self, decode_unicode: bool = True):
        for idx, line in enumerate(self._lines):
            if self._error_mid_stream is not None and idx == len(self._lines) - 1:
                raise self._error_mid_stream
            yield line


def sse(*tokens: str) -> list[str]:
    lines = [": OPENROUTER PROCESSING", ""]
    lines += [f"data: {json.dumps({'choices': [{'delta': {'content': t}}]})}" for t in tokens]
    return lines + ["data: [DONE]"]


import json


def install_stream_post(monkeypatch, *scripted):
    calls: list[dict] = []
    queue = list(scripted)

    def fake_post(url, *, headers=None, json=None, timeout=None, stream=False):
        calls.append({"url": url, "headers": headers, "json": json, "timeout": timeout, "stream": stream})
        if not queue:
            raise AssertionError("requests.post called more times than scripted")
        item = queue.pop(0)
        if isinstance(item, BaseException):
            raise item
        return item

    monkeypatch.setattr(openrouter_module.requests, "post", fake_post)
    monkeypatch.setattr(openrouter_module.time, "sleep", lambda _seconds: None)
    return calls


def test_stream_yields_tokens_in_order_and_ignores_comments(monkeypatch):
    calls = install_stream_post(monkeypatch, FakeStreamResponse(sse("hel", "lo")))
    client = OpenRouterClient(make_settings())
    tokens = list(client.stream_chat("sys", TURNS))
    assert tokens == ["hel", "lo"]
    assert calls[0]["stream"] is True
    assert calls[0]["json"]["stream"] is True


def test_stream_http_500_before_token_retries_then_succeeds(monkeypatch):
    calls = install_stream_post(
        monkeypatch,
        FakeStreamResponse(status_code=500, text="server err"),
        FakeStreamResponse(sse("ok")),
    )
    client = OpenRouterClient(make_settings())
    assert list(client.stream_chat("sys", TURNS)) == ["ok"]
    assert len(calls) == 2


def test_stream_http_400_gives_up_without_retry(monkeypatch):
    calls = install_stream_post(
        monkeypatch,
        FakeStreamResponse(status_code=400, text="bad request"),
        FakeStreamResponse(sse("never")),
    )
    client = OpenRouterClient(make_settings())
    with pytest.raises(LLMClientError, match="http_400"):
        list(client.stream_chat("sys", TURNS))
    assert len(calls) == 1


def test_stream_error_chunk_before_first_token_is_retried(monkeypatch):
    err_lines = [f"data: {json.dumps({'error': {'message': 'overloaded'}})}"]
    calls = install_stream_post(
        monkeypatch,
        FakeStreamResponse(err_lines),
        FakeStreamResponse(sse("recovered")),
    )
    client = OpenRouterClient(make_settings())
    assert list(client.stream_chat("sys", TURNS)) == ["recovered"]
    assert len(calls) == 2


def test_stream_error_after_first_token_raises_without_retry(monkeypatch):
    lines = [
        f"data: {json.dumps({'choices': [{'delta': {'content': 'hi'}}]})}",
        f"data: {json.dumps({'error': {'message': 'midstream fail'}})}",
    ]
    calls = install_stream_post(
        monkeypatch,
        FakeStreamResponse(lines),
        FakeStreamResponse(sse("never")),
    )
    client = OpenRouterClient(make_settings())
    gen = client.stream_chat("sys", TURNS)
    assert next(gen) == "hi"
    with pytest.raises(LLMClientError, match="stream interrupted"):
        next(gen)
    assert len(calls) == 1


def test_stream_empty_raises(monkeypatch):
    install_stream_post(
        monkeypatch,
        FakeStreamResponse([": keepalive", "data: [DONE]"]),
        FakeStreamResponse([": keepalive", "data: [DONE]"]),
    )
    client = OpenRouterClient(make_settings())
    with pytest.raises(LLMClientError, match="empty_stream"):
        list(client.stream_chat("sys", TURNS))
