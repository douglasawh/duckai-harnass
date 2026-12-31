"""Multi-turn transcript serialization and rough token estimation."""

from __future__ import annotations

from collections.abc import Sequence

from duckai_harness.models import ChatMessage, UsageInfo

ROLE_LABELS = {
    "system": "System",
    "developer": "Developer",
    "user": "User",
    "assistant": "Assistant",
    "tool": "Tool",
}


def estimate_tokens(text: str) -> int:
    """Roughly estimate token count using the classic len // 4 heuristic.

    Consumer UI bridges do not receive tokenizer counts from the backend,
    so we expose an explicit estimate with ``estimated=True``.
    """
    if not text:
        return 0
    return max(1, len(text) // 4)


def _flatten_content(content: str | list[dict] | None) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content.strip()
    parts: list[str] = []
    for block in content:
        if isinstance(block, dict) and block.get("type") == "text":
            parts.append(str(block.get("text", "")).strip())
    return "\n".join(p for p in parts if p)


def serialize_transcript(messages: Sequence[ChatMessage]) -> str:
    """Serialize a multi-turn OpenAI message list into a single clean prompt.

    Duck.ai's web UI accepts one user prompt per turn in a fresh chat box.
    For a single user message, we pass it straight through. For multi-turn
    conversations, we format each role clearly and end with an ``Assistant:``
    cue so the model continues the conversation naturally.
    """
    if len(messages) == 1 and messages[0].role == "user":
        return _flatten_content(messages[0].content)

    lines: list[str] = []
    for msg in messages:
        label = ROLE_LABELS.get(msg.role, msg.role.title())
        body = _flatten_content(msg.content)
        if body:
            lines.append(f"{label}: {body}")

    if not lines:
        return ""

    if messages[-1].role != "assistant":
        lines.append("Assistant:")
    return "\n\n".join(lines)


def estimate_usage(prompt_text: str, completion_text: str) -> UsageInfo:
    """Build an estimated UsageInfo object from prompt and completion text."""
    prompt_tokens = estimate_tokens(prompt_text)
    completion_tokens = estimate_tokens(completion_text)
    return UsageInfo(
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        total_tokens=prompt_tokens + completion_tokens,
        estimated=True,
    )
