"""Unit tests for LLMChain: ordered fallback behind a single LLMPort."""

from __future__ import annotations

import pytest

from kestrel.domain.exceptions import LLMClientError
from kestrel.domain.models import ChatMessage
from kestrel.infrastructure.llm.chain import LLMChain
from tests.helpers import FakeLLM

TURNS = [ChatMessage(role="user", content="hello")]
JSON_FORMAT = {"type": "json_object"}


def make_chain(*names: str, supports_structured: dict[str, bool] | None = None, replies=None):
    backends = dict(replies or {})
    return LLMChain(
        role="supervisor",
        order=list(names),
        backends=backends,
        supports_structured=supports_structured,
    )


def test_uses_first_backend_when_it_succeeds():
    primary = FakeLLM(["from primary"], backend_name="primary")
    secondary = FakeLLM(["from secondary"], backend_name="secondary")
    chain = make_chain("primary", "secondary", replies={"primary": primary, "secondary": secondary})

    assert chain.chat("system", TURNS, None, 321, 0.4) == "from primary"
    assert len(primary.calls) == 1
    assert secondary.calls == []
    assert chain.last_backend_used == "primary"
    assert chain.status() == {
        "role": "supervisor",
        "order": ["primary", "secondary"],
        "last_backend_used": "primary",
    }


def test_forwards_every_argument_to_the_backend():
    backend = FakeLLM(["ok"])
    chain = make_chain("only", replies={"only": backend})
    chain.chat("the system prompt", TURNS, None, max_tokens=123, temperature=0.7)
    call = backend.calls[0]
    assert call["system_prompt"] == "the system prompt"
    assert call["turns"] == TURNS
    assert call["response_format"] is None
    assert call["max_tokens"] == 123
    assert call["temperature"] == 0.7


def test_falls_back_to_next_backend_when_first_raises():
    primary = FakeLLM([RuntimeError("primary is down")], backend_name="primary")
    secondary = FakeLLM(["from secondary"], backend_name="secondary")
    chain = make_chain("primary", "secondary", replies={"primary": primary, "secondary": secondary})

    assert chain.chat("system", TURNS) == "from secondary"
    assert len(primary.calls) == 1
    assert len(secondary.calls) == 1
    assert chain.last_backend_used == "secondary"


def test_falls_back_on_llm_client_error_from_first_backend():
    primary = FakeLLM([LLMClientError("rate limited")], backend_name="primary")
    secondary = FakeLLM(["fallback reply"], backend_name="secondary")
    chain = make_chain("primary", "secondary", replies={"primary": primary, "secondary": secondary})
    assert chain.chat("system", TURNS) == "fallback reply"
    assert chain.last_backend_used == "secondary"


def test_middle_backend_fails_and_last_backend_succeeds():
    first = FakeLLM([RuntimeError("first down")], backend_name="first")
    second = FakeLLM([RuntimeError("second down")], backend_name="second")
    third = FakeLLM(["third wins"], backend_name="third")
    chain = make_chain(
        "first", "second", "third",
        replies={"first": first, "second": second, "third": third},
    )
    assert chain.chat("system", TURNS) == "third wins"
    assert len(first.calls) == 1
    assert len(second.calls) == 1
    assert len(third.calls) == 1
    assert chain.last_backend_used == "third"


def test_empty_response_is_treated_as_a_failure_and_falls_back():
    primary = FakeLLM(["   "], backend_name="primary")
    secondary = FakeLLM(["real answer"], backend_name="secondary")
    chain = make_chain("primary", "secondary", replies={"primary": primary, "secondary": secondary})
    assert chain.chat("system", TURNS) == "real answer"
    assert len(primary.calls) == 1
    assert chain.last_backend_used == "secondary"


def test_single_backend_empty_response_raises():
    chain = make_chain("only", replies={"only": FakeLLM([""])})
    with pytest.raises(LLMClientError, match="all backends failed"):
        chain.chat("system", TURNS)


def test_all_backends_failing_raises_with_every_error_named():
    primary = FakeLLM([RuntimeError("primary boom")], backend_name="primary")
    secondary = FakeLLM([LLMClientError("secondary boom")], backend_name="secondary")
    chain = make_chain("primary", "secondary", replies={"primary": primary, "secondary": secondary})
    with pytest.raises(LLMClientError) as excinfo:
        chain.chat("system", TURNS)
    message = str(excinfo.value)
    assert "LLMChain 'supervisor'" in message
    assert "primary: primary boom" in message
    assert "secondary: secondary boom" in message
    assert chain.last_backend_used is None


def test_unknown_backend_in_order_is_rejected_at_construction():
    with pytest.raises(LLMClientError, match="unknown backend"):
        LLMChain(role="supervisor", order=["missing"], backends={})


def test_empty_order_is_rejected_at_construction():
    with pytest.raises(LLMClientError, match="order is empty"):
        LLMChain(role="supervisor", order=[], backends={"a": FakeLLM(["x"])})


def test_structured_request_skips_backends_that_do_not_support_it():
    primary = FakeLLM(['{"action":"chat"}'], backend_name="primary")
    secondary = FakeLLM(['{"action":"chat"}'], backend_name="secondary")
    chain = make_chain(
        "primary", "secondary",
        supports_structured={"primary": False, "secondary": True},
        replies={"primary": primary, "secondary": secondary},
    )
    assert chain.chat("system", TURNS, response_format=JSON_FORMAT) == '{"action":"chat"}'
    assert primary.calls == []
    assert len(secondary.calls) == 1
    assert secondary.calls[0]["response_format"] == JSON_FORMAT
    assert chain.status()["last_backend_used"] == "secondary"


def test_structured_request_is_ignored_when_no_format_is_asked_for():
    primary = FakeLLM(["plain"], backend_name="primary")
    secondary = FakeLLM(["other"], backend_name="secondary")
    chain = make_chain(
        "primary", "secondary",
        supports_structured={"primary": False, "secondary": True},
        replies={"primary": primary, "secondary": secondary},
    )
    assert chain.chat("system", TURNS, response_format=None) == "plain"
    assert len(primary.calls) == 1
    assert secondary.calls == []


def test_structured_request_raises_when_no_backend_supports_it():
    primary = FakeLLM(["unused"], backend_name="primary")
    chain = make_chain(
        "primary", supports_structured={"primary": False},
        replies={"primary": primary},
    )
    with pytest.raises(LLMClientError, match="all backends failed"):
        chain.chat("system", TURNS, response_format=JSON_FORMAT)
    assert primary.calls == []


def test_backends_are_structured_supported_by_default():
    primary = FakeLLM(['{"ok": true}'], backend_name="primary")
    chain = make_chain("primary", replies={"primary": primary})
    assert chain.chat("system", TURNS, response_format=JSON_FORMAT) == '{"ok": true}'


# --------------------------------------------------------------------------- #
# Streaming failover                                                           #
# --------------------------------------------------------------------------- #
def test_stream_falls_back_when_first_backend_fails_before_first_token():
    primary = FakeLLM([LLMClientError("down")], backend_name="primary")
    secondary = FakeLLM(["hello"], chunk_size=2, backend_name="secondary")
    chain = make_chain("primary", "secondary", replies={"primary": primary, "secondary": secondary})

    assert list(chain.stream_chat("system", TURNS)) == ["he", "ll", "o"]
    assert chain.last_backend_used == "secondary"


def test_stream_raises_without_failover_after_first_token():
    primary = FakeLLM(["hello"], chunk_size=2, fail_after_chunks=1, backend_name="primary")
    secondary = FakeLLM(["never"], backend_name="secondary")
    chain = make_chain("primary", "secondary", replies={"primary": primary, "secondary": secondary})

    gen = chain.stream_chat("system", TURNS)
    assert next(gen) == "he"
    with pytest.raises(LLMClientError, match="died mid-stream"):
        next(gen)
    assert secondary.calls == []


def test_stream_all_backends_failing_raises():
    primary = FakeLLM([LLMClientError("p down")], backend_name="primary")
    secondary = FakeLLM([RuntimeError("s down")], backend_name="secondary")
    chain = make_chain("primary", "secondary", replies={"primary": primary, "secondary": secondary})

    with pytest.raises(LLMClientError, match="all backends failed"):
        list(chain.stream_chat("system", TURNS))


def test_stream_skips_backend_without_structured_output_support():
    primary = FakeLLM(["unused"], backend_name="primary")
    secondary = FakeLLM(["ok"], chunk_size=1, backend_name="secondary")
    chain = make_chain(
        "primary", "secondary",
        supports_structured={"primary": False, "secondary": True},
        replies={"primary": primary, "secondary": secondary},
    )
    assert list(chain.stream_chat("system", TURNS, response_format=JSON_FORMAT)) == ["o", "k"]
    assert primary.calls == []
