"""Unit tests for the in-memory ConversationPort adapter."""

from __future__ import annotations

from kestrel.infrastructure.state.in_memory_conversation import InMemoryConversation


def test_recent_is_empty_initially():
    assert InMemoryConversation().recent() == []


def test_add_user_and_assistant_keep_order():
    conversation = InMemoryConversation(max_turns=5)
    conversation.add_user("hello")
    conversation.add_assistant("hi there")
    conversation.add_user("status?")
    recent = conversation.recent()
    assert [(m.role, m.content) for m in recent] == [
        ("user", "hello"),
        ("assistant", "hi there"),
        ("user", "status?"),
    ]


def test_recent_returns_a_copy():
    conversation = InMemoryConversation()
    conversation.add_user("hello")
    snapshot = conversation.recent()
    snapshot.append("mutated")  # type: ignore[arg-type]
    assert len(conversation.recent()) == 1


def test_history_is_bounded_to_max_turns_exchanges():
    conversation = InMemoryConversation(max_turns=2)  # 2 exchanges = 4 messages
    for index in range(5):
        conversation.add_user(f"user {index}")
        conversation.add_assistant(f"assistant {index}")
    recent = conversation.recent()
    assert len(recent) == 4
    assert [(m.role, m.content) for m in recent] == [
        ("user", "user 3"),
        ("assistant", "assistant 3"),
        ("user", "user 4"),
        ("assistant", "assistant 4"),
    ]


def test_max_turns_below_one_is_treated_as_one():
    conversation = InMemoryConversation(max_turns=0)
    conversation.add_user("old")
    conversation.add_assistant("old reply")
    conversation.add_user("new")
    conversation.add_assistant("new reply")
    assert [m.content for m in conversation.recent()] == ["new", "new reply"]


def test_clear_empties_history():
    conversation = InMemoryConversation()
    conversation.add_user("hello")
    conversation.add_assistant("hi")
    conversation.clear()
    assert conversation.recent() == []
