#!/usr/bin/env python3
"""Interactive classroom demo for duckai-harness.

Runs completely offline with mocked adapters by default so instructors can show
students three core behaviors in under five seconds:
1. Streaming SSE output through the Duck.ai UI harness (with estimated tokens).
2. Immediate fail-fast circuit breaker tripping on HTTP 418 / 429 (zero retries).
3. Side-by-side comparison: Duck.ai HTTP 400 unsupported_feature vs. native tool
   calling on the OpenAI-compatible fallback adapter.
"""

from __future__ import annotations

import asyncio
import json
import sys
from collections.abc import AsyncIterator
from pathlib import Path

import httpx

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from fastapi.testclient import TestClient

from duckai_harness.adapter import RateLimitError
from duckai_harness.config import Settings
from duckai_harness.duckai_adapter import DuckAIBrowserAdapter
from duckai_harness.fallback_adapter import OpenAICompatFallbackAdapter
from duckai_harness.rate_limiter import CircuitBreaker, SingleFlightRateLimiter
from duckai_harness.server import create_app

LOCAL_BASE_URL = "http://127.0.0.1"


class DemoDuckAIDriver:
    """In-memory stand-in for PlaywrightDuckAIDriver for classroom demos."""

    def __init__(self, *, fail_with_status: int | None = None) -> None:
        self.fail_with_status = fail_with_status
        self.calls = 0

    async def start(self) -> None:
        return None

    async def send_prompt(
        self,
        prompt: str,
        *,
        model: str,
        timeout_s: float,
    ) -> AsyncIterator[str]:
        del model, timeout_s
        self.calls += 1
        if self.fail_with_status is not None:
            raise RateLimitError(
                f"Upstream Duck.ai returned HTTP {self.fail_with_status}.",
                status_code=self.fail_with_status,
            )
        words = (
            f"Single-flight harness received {len(prompt)} chars and is streaming safely "
            "without retrying or bypassing limits."
        ).split(" ")
        for i, word in enumerate(words):
            await asyncio.sleep(0.02)
            yield word + ("" if i == len(words) - 1 else " ")

    async def aclose(self) -> None:
        return None


def demo_streaming() -> None:
    print("\n=== 1. Streaming SSE via DuckAIBrowserAdapter (mocked UI) ===")
    driver = DemoDuckAIDriver()
    adapter = DuckAIBrowserAdapter(
        driver=driver,
        rate_limiter=SingleFlightRateLimiter(min_interval_s=0.05),
        circuit_breaker=CircuitBreaker(cooldown_s=60.0),
    )
    app = create_app(settings=Settings(provider="duckai"), adapter=adapter)
    with (
        TestClient(app, base_url=LOCAL_BASE_URL) as client,
        client.stream(
            "POST",
            "/v1/chat/completions",
            json={
                "model": "gpt-4o-mini",
                "stream": True,
                "messages": [{"role": "user", "content": "Explain single-flight rate limiting."}],
            },
        ) as resp,
    ):
        print(f"HTTP {resp.status_code}")
        print("Output: ", end="")
        for line in resp.iter_lines():
            stripped = line.strip()
            if not stripped.startswith("data: "):
                continue
            payload = stripped[len("data: ") :]
            if payload == "[DONE]":
                break
            chunk = json.loads(payload)
            delta = chunk["choices"][0]["delta"]
            if "content" in delta:
                print(delta["content"], end="", flush=True)
        print()


def demo_circuit_breaker() -> None:
    print("\n=== 2. Fail-Fast Circuit Breaker on HTTP 418 / 429 ===")
    driver = DemoDuckAIDriver(fail_with_status=418)
    adapter = DuckAIBrowserAdapter(
        driver=driver,
        rate_limiter=SingleFlightRateLimiter(min_interval_s=0.0),
        circuit_breaker=CircuitBreaker(cooldown_s=120.0),
    )
    app = create_app(settings=Settings(provider="duckai"), adapter=adapter)
    with TestClient(app, base_url=LOCAL_BASE_URL) as client:
        first = client.post(
            "/v1/chat/completions",
            json={"model": "gpt-4o-mini", "messages": [{"role": "user", "content": "Hello"}]},
        )
        print(f"Request 1 -> HTTP {first.status_code}: {first.json()['error']['message']}")
        second = client.post(
            "/v1/chat/completions",
            json={"model": "gpt-4o-mini", "messages": [{"role": "user", "content": "Retry?"}]},
        )
        print(f"Request 2 -> HTTP {second.status_code}: {second.json()['error']['message']}")
        print(f"Driver calls executed: {driver.calls} (second call blocked locally!)")


def demo_tool_calling_comparison() -> None:
    print("\n=== 3. Side-by-Side Tool Calling: Consumer UI vs. API Fallback ===")
    tool_payload = {
        "model": "gpt-4o-mini",
        "messages": [{"role": "user", "content": "What is the weather in Minneapolis?"}],
        "tools": [
            {
                "type": "function",
                "function": {
                    "name": "get_weather",
                    "parameters": {"type": "object", "properties": {"city": {"type": "string"}}},
                },
            }
        ],
    }

    duck_app = create_app(
        settings=Settings(provider="duckai"),
        adapter=DuckAIBrowserAdapter(driver=DemoDuckAIDriver()),
    )
    with TestClient(duck_app, base_url=LOCAL_BASE_URL) as client:
        duck_resp = client.post("/v1/chat/completions", json=tool_payload)
        print(
            f"Duck.ai UI adapter -> HTTP {duck_resp.status_code} "
            f"code={duck_resp.json()['error']['code']}"
        )

    def mock_upstream(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "id": "chatcmpl-demo-tool",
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
                                    "id": "call_1",
                                    "type": "function",
                                    "function": {
                                        "name": "get_weather",
                                        "arguments": '{"city": "Minneapolis"}',
                                    },
                                }
                            ],
                        },
                        "finish_reason": "tool_calls",
                    }
                ],
                "usage": {"prompt_tokens": 24, "completion_tokens": 18, "total_tokens": 42},
            },
        )

    transport = httpx.MockTransport(mock_upstream)
    fallback_adapter = OpenAICompatFallbackAdapter(
        base_url="http://127.0.0.1:11434/v1",
        client=httpx.AsyncClient(transport=transport),
    )
    fallback_app = create_app(
        settings=Settings(provider="fallback"),
        adapter=fallback_adapter,
    )
    with TestClient(fallback_app, base_url=LOCAL_BASE_URL) as client:
        fb_resp = client.post("/v1/chat/completions", json=tool_payload)
        tool_call = fb_resp.json()["choices"][0]["message"]["tool_calls"][0]
        print(
            f"API fallback adapter -> HTTP {fb_resp.status_code} "
            f"tool_call={tool_call['function']['name']}({tool_call['function']['arguments']})"
        )


def main() -> None:
    print("duckai-harness Classroom Demo (Loopback-only, Zero Limit Bypass)")
    demo_streaming()
    demo_circuit_breaker()
    demo_tool_calling_comparison()


if __name__ == "__main__":
    main()
