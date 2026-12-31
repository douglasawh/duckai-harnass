"""Tests for DuckAIBrowserAdapter with mocked BrowserDriver."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator

import pytest

from duckai_harness.adapter import RateLimitError, UnsupportedFeatureError
from duckai_harness.duckai_adapter import DuckAIBrowserAdapter
from duckai_harness.duckai_selectors import detect_rate_limit_banner
from duckai_harness.models import ChatCompletionRequest, ChatMessage
from duckai_harness.rate_limiter import CircuitBreaker, SingleFlightRateLimiter


class MockDriver:
    def __init__(
        self,
        chunks: list[str] | None = None,
        error: Exception | None = None,
    ) -> None:
        self.chunks = chunks or ["Hello ", "world!"]
        self.error = error
        self.calls: list[str] = []
        self.closed = False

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
        self.calls.append(prompt)
        if self.error is not None:
            raise self.error
        for chunk in self.chunks:
            yield chunk

    async def aclose(self) -> None:
        self.closed = True


def _make_request(
    content: str = "Hi",
    *,
    tools: list[dict] | None = None,
    functions: list[dict] | None = None,
) -> ChatCompletionRequest:
    return ChatCompletionRequest(
        model="gpt-4o-mini",
        messages=[ChatMessage(role="user", content=content)],
        tools=tools,
        functions=functions,
    )


def test_complete_returns_estimated_usage() -> None:
    driver = MockDriver(chunks=["Hello ", "class!"])
    adapter = DuckAIBrowserAdapter(
        driver=driver,
        rate_limiter=SingleFlightRateLimiter(min_interval_s=0.0),
        circuit_breaker=CircuitBreaker(cooldown_s=60.0),
    )

    resp = asyncio.run(adapter.complete(_make_request("Explain streaming")))
    assert resp.choices[0].message["content"] == "Hello class!"
    assert resp.usage.estimated is True
    assert driver.calls == ["Explain streaming"]


def test_stream_yields_role_content_and_stop() -> None:
    driver = MockDriver(chunks=["One ", "two"])
    adapter = DuckAIBrowserAdapter(
        driver=driver,
        rate_limiter=SingleFlightRateLimiter(min_interval_s=0.0),
    )

    async def collect() -> list[dict]:
        return [chunk async for chunk in adapter.stream(_make_request("Count"))]

    chunks = asyncio.run(collect())
    assert chunks[0]["choices"][0]["delta"] == {"role": "assistant"}
    assert chunks[1]["choices"][0]["delta"] == {"content": "One "}
    assert chunks[2]["choices"][0]["delta"] == {"content": "two"}
    assert chunks[3]["choices"][0]["finish_reason"] == "stop"


@pytest.mark.parametrize("status_code", [418, 429])
def test_circuit_breaker_trips_on_418_and_429(status_code: int) -> None:
    driver = MockDriver(
        error=RateLimitError(f"HTTP {status_code}", status_code=status_code),
    )
    breaker = CircuitBreaker(cooldown_s=120.0)
    adapter = DuckAIBrowserAdapter(
        driver=driver,
        rate_limiter=SingleFlightRateLimiter(min_interval_s=0.0),
        circuit_breaker=breaker,
    )

    with pytest.raises(RateLimitError) as first_exc:
        asyncio.run(adapter.complete(_make_request("First")))
    assert first_exc.value.status_code == status_code
    assert breaker.state().is_open

    # Second request must fail fast without calling the driver again.
    with pytest.raises(RateLimitError) as second_exc:
        asyncio.run(adapter.complete(_make_request("Second")))
    assert second_exc.value.status_code == 429
    assert len(driver.calls) == 1


def test_tool_calling_rejected_with_http_400() -> None:
    driver = MockDriver()
    adapter = DuckAIBrowserAdapter(driver=driver)

    req_tools = _make_request(
        "Weather?",
        tools=[{"type": "function", "function": {"name": "get_weather"}}],
    )
    with pytest.raises(UnsupportedFeatureError) as exc_info:
        asyncio.run(adapter.complete(req_tools))
    assert exc_info.value.status_code == 400
    assert exc_info.value.code == "unsupported_feature"
    assert exc_info.value.param == "tools"
    assert driver.calls == []

    req_funcs = _make_request("Weather?", functions=[{"name": "get_weather"}])
    with pytest.raises(UnsupportedFeatureError) as func_exc:
        asyncio.run(adapter.complete(req_funcs))
    assert func_exc.value.status_code == 400
    assert func_exc.value.param == "functions"


def test_ui_rate_limit_banner_detection() -> None:
    assert detect_rate_limit_banner("You have reached your daily usage limit.") is not None
    assert detect_rate_limit_banner("Too many requests, please try again later.") is not None
    assert detect_rate_limit_banner("Here is a helpful Python example.") is None
