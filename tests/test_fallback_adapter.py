"""Tests for OpenAICompatFallbackAdapter using httpx.MockTransport."""

from __future__ import annotations

import asyncio
import json

import httpx
import pytest

from duckai_harness.adapter import ProviderError, RateLimitError
from duckai_harness.fallback_adapter import OpenAICompatFallbackAdapter
from duckai_harness.models import ChatCompletionRequest, ChatMessage


def test_fallback_complete_preserves_tool_calls() -> None:
    captured: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["url"] = str(request.url)
        captured["auth"] = request.headers.get("Authorization")
        captured["body"] = json.loads(request.content.decode("utf-8"))
        return httpx.Response(
            200,
            json={
                "id": "chatcmpl-fallback-1",
                "object": "chat.completion",
                "created": 1700000000,
                "model": "llama3.2",
                "choices": [
                    {
                        "index": 0,
                        "message": {
                            "role": "assistant",
                            "content": None,
                            "tool_calls": [
                                {
                                    "id": "call_abc",
                                    "type": "function",
                                    "function": {
                                        "name": "get_weather",
                                        "arguments": '{"city":"Minneapolis"}',
                                    },
                                }
                            ],
                        },
                        "finish_reason": "tool_calls",
                    }
                ],
                "usage": {"prompt_tokens": 18, "completion_tokens": 14, "total_tokens": 32},
            },
        )

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    adapter = OpenAICompatFallbackAdapter(
        base_url="http://127.0.0.1:11434/v1",
        api_key="test-key",
        client=client,
    )
    req = ChatCompletionRequest(
        model="llama3.2",
        messages=[ChatMessage(role="user", content="Weather in Minneapolis?")],
        tools=[{"type": "function", "function": {"name": "get_weather"}}],
    )

    resp = asyncio.run(adapter.complete(req))
    assert captured["url"] == "http://127.0.0.1:11434/v1/chat/completions"
    assert captured["auth"] == "Bearer test-key"
    assert "tools" in captured["body"]
    assert resp.choices[0].finish_reason == "tool_calls"
    assert resp.usage.estimated is False
    assert resp.usage.total_tokens == 32


def test_fallback_stream_parses_sse_chunks() -> None:
    sse_body = (
        'data: {"id":"c1","object":"chat.completion.chunk","created":1,'
        '"model":"llama3.2","choices":[{"index":0,"delta":{"content":"Hi "},'
        '"finish_reason":null}]}\n\n'
        'data: {"id":"c1","object":"chat.completion.chunk","created":1,'
        '"model":"llama3.2","choices":[{"index":0,"delta":{"content":"there"},'
        '"finish_reason":"stop"}]}\n\n'
        "data: [DONE]\n\n"
    )

    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, text=sse_body, headers={"content-type": "text/event-stream"})

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    adapter = OpenAICompatFallbackAdapter(client=client)
    req = ChatCompletionRequest(
        model="llama3.2",
        stream=True,
        messages=[ChatMessage(role="user", content="Say hi")],
    )

    async def collect() -> list[dict]:
        return [chunk async for chunk in adapter.stream(req)]

    chunks = asyncio.run(collect())
    assert len(chunks) == 2
    assert chunks[0]["choices"][0]["delta"]["content"] == "Hi "
    assert chunks[1]["choices"][0]["delta"]["content"] == "there"


def test_fallback_raises_rate_limit_error_on_429_with_retry_after() -> None:
    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            429,
            headers={"Retry-After": "45"},
            json={"error": {"message": "slow down"}},
        )

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    adapter = OpenAICompatFallbackAdapter(client=client)
    req = ChatCompletionRequest(
        model="llama3.2",
        messages=[ChatMessage(role="user", content="Hi")],
    )

    with pytest.raises(RateLimitError) as exc_info:
        asyncio.run(adapter.complete(req))
    assert exc_info.value.status_code == 429
    assert exc_info.value.retry_after_s == pytest.approx(45.0)


def test_fallback_classifies_timeout_and_network_errors() -> None:
    def timeout_handler(_request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("timed out")

    def net_handler(_request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("connection refused")

    req = ChatCompletionRequest(
        model="llama3.2",
        messages=[ChatMessage(role="user", content="Hi")],
    )

    timeout_adapter = OpenAICompatFallbackAdapter(
        client=httpx.AsyncClient(transport=httpx.MockTransport(timeout_handler))
    )
    with pytest.raises(ProviderError) as timeout_exc:
        asyncio.run(timeout_adapter.complete(req))
    assert timeout_exc.value.status_code == 504
    assert timeout_exc.value.code == "upstream_timeout"

    net_adapter = OpenAICompatFallbackAdapter(
        client=httpx.AsyncClient(transport=httpx.MockTransport(net_handler))
    )
    with pytest.raises(ProviderError) as net_exc:
        asyncio.run(net_adapter.complete(req))
    assert net_exc.value.status_code == 502
    assert net_exc.value.code == "upstream_network_error"


def test_fallback_list_models() -> None:
    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={"object": "list", "data": [{"id": "llama3.2", "owned_by": "ollama"}]},
        )

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    adapter = OpenAICompatFallbackAdapter(client=client)
    models = asyncio.run(adapter.list_models())
    assert [m.id for m in models] == ["llama3.2"]
