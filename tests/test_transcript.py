"""Tests for multi-turn transcript serialization and token estimation."""

from __future__ import annotations

from duckai_harness.models import ChatMessage
from duckai_harness.transcript import estimate_tokens, estimate_usage, serialize_transcript


def test_single_user_message_passes_through() -> None:
    messages = [ChatMessage(role="user", content="  Hello Duck.ai!  ")]
    assert serialize_transcript(messages) == "Hello Duck.ai!"


def test_multi_turn_transcript_serializes_roles() -> None:
    messages = [
        ChatMessage(role="system", content="You are concise."),
        ChatMessage(role="user", content="Hi"),
        ChatMessage(role="assistant", content="Hello!"),
        ChatMessage(role="user", content="What is TCP?"),
    ]
    serialized = serialize_transcript(messages)
    assert "System: You are concise." in serialized
    assert "User: Hi" in serialized
    assert "Assistant: Hello!" in serialized
    assert "User: What is TCP?" in serialized
    assert serialized.endswith("Assistant:")


def test_structured_text_blocks_are_flattened() -> None:
    messages = [
        ChatMessage(
            role="user",
            content=[
                {"type": "text", "text": "Line one."},
                {"type": "text", "text": "Line two."},
            ],
        )
    ]
    assert serialize_transcript(messages) == "Line one.\nLine two."


def test_estimate_tokens_uses_len_div_4() -> None:
    assert estimate_tokens("") == 0
    assert estimate_tokens("hi") == 1
    assert estimate_tokens("a" * 40) == 10


def test_estimate_usage_flags_estimated_true() -> None:
    usage = estimate_usage("a" * 20, "b" * 12)
    assert usage.prompt_tokens == 5
    assert usage.completion_tokens == 3
    assert usage.total_tokens == 8
    assert usage.estimated is True
