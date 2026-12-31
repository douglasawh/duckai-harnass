"""OpenAI-compatible request, response, and SSE streaming Pydantic models."""

from __future__ import annotations

import time
import uuid
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field


class ChatMessage(BaseModel):
    """Single message in an OpenAI-compatible chat completion request."""

    model_config = ConfigDict(extra="allow")

    role: Literal["system", "user", "assistant", "tool", "developer"]
    content: str | list[dict[str, Any]] | None = None
    name: str | None = None
    tool_calls: list[dict[str, Any]] | None = None
    tool_call_id: str | None = None


class ChatCompletionRequest(BaseModel):
    """Subset of OpenAI POST /v1/chat/completions schema relevant to teaching."""

    model_config = ConfigDict(extra="allow")

    model: str = "gpt-4o-mini"
    messages: list[ChatMessage] = Field(min_length=1)
    stream: bool = False
    temperature: float | None = None
    max_tokens: int | None = None
    tools: list[dict[str, Any]] | None = None
    tool_choice: Any = None
    functions: list[dict[str, Any]] | None = None
    function_call: Any = None

    @property
    def uses_tool_calling(self) -> bool:
        """Return True if the caller requested OpenAI tool or function calling."""
        return bool(
            self.tools
            or self.functions
            or self.tool_choice is not None
            or self.function_call is not None
        )


class UsageInfo(BaseModel):
    """Token usage counts (estimated as len//4 for consumer UI bridges)."""

    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    estimated: bool = False


class ChatCompletionChoice(BaseModel):
    """Non-streaming completion choice."""

    index: int = 0
    message: dict[str, Any]
    finish_reason: str | None = "stop"


class ChatCompletionResponse(BaseModel):
    """Non-streaming OpenAI-compatible chat completion response."""

    id: str = Field(default_factory=lambda: f"chatcmpl-{uuid.uuid4().hex[:12]}")
    object: str = "chat.completion"
    created: int = Field(default_factory=lambda: int(time.time()))
    model: str
    choices: list[ChatCompletionChoice]
    usage: UsageInfo


class ModelCard(BaseModel):
    """Single model entry returned by GET /v1/models."""

    id: str
    object: str = "model"
    created: int = 1700000000
    owned_by: str


class ModelListResponse(BaseModel):
    """Response schema for GET /v1/models."""

    object: str = "list"
    data: list[ModelCard]


def build_error_payload(
    message: str,
    *,
    error_type: str = "invalid_request_error",
    code: str | None = None,
    param: str | None = None,
) -> dict[str, dict[str, Any]]:
    """Build an OpenAI-style JSON error envelope."""
    return {
        "error": {
            "message": message,
            "type": error_type,
            "param": param,
            "code": code,
        }
    }


def make_sse_chunk(
    completion_id: str,
    created: int,
    model: str,
    *,
    delta: dict[str, Any],
    finish_reason: str | None = None,
) -> dict[str, Any]:
    """Construct a single OpenAI chat.completion.chunk SSE payload."""
    return {
        "id": completion_id,
        "object": "chat.completion.chunk",
        "created": created,
        "model": model,
        "choices": [
            {
                "index": 0,
                "delta": delta,
                "finish_reason": finish_reason,
            }
        ],
    }
