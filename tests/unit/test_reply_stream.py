"""Unit tests for StreamingReplyExtractor and visible_text."""

from __future__ import annotations

import json

import pytest

from kestrel.application.reply_stream import StreamingReplyExtractor, visible_text


def stream(raw: str, size: int = 1) -> str:
    ex, out = StreamingReplyExtractor(), ""
    for i in range(0, len(raw), size):
        out += ex.feed(raw[i : i + size])
    return out


@pytest.mark.parametrize("size", [1, 2, 3, 7, 1000])
def test_chat_message_streams_exactly(size: int):
    msg = 'He said "hi"\nline2 \\ back \u00e9 \u2603 \U0001F600'
    raw = json.dumps({"action": "chat", "message": msg}, ensure_ascii=True)
    assert stream(raw, size) == msg


def test_message_before_action_is_held_back():
    ex = StreamingReplyExtractor()
    assert ex.feed('{"message": "hel') == ""
    assert ex.feed('lo", "action": "chat"}') == "hello"


def test_non_chat_actions_stream_nothing():
    assert stream('{"action": "start_job_search"}') == ""
    assert stream('{"action": "start_task", "subagent": "general", "task": "x"}') == ""
    assert stream('{"action": "cancel_task"}') == ""


def test_plain_text_and_code_fence():
    assert stream("just text") == "just text"
    assert stream('```json\n{"action":"chat","message":"yo"}\n```', 2) == "yo"


def test_incomplete_escape_is_not_emitted():
    assert visible_text('{"action":"chat","message":"a\\') == "a"
    assert visible_text('{"action":"chat","message":"a\\u26') == "a"
