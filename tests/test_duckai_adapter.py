"""Tests for DuckAIBrowserAdapter with mocked BrowserDriver."""

from __future__ import annotations

import asyncio
import os
import socket
import stat
from collections.abc import AsyncIterator
from pathlib import Path

import pytest

from duckai_harness.adapter import ProviderError, RateLimitError, UnsupportedFeatureError
from duckai_harness.duckai_adapter import (
    DuckAIBrowserAdapter,
    detect_stale_lockfiles,
    ensure_secure_profile_dir,
)
from duckai_harness.duckai_selectors import detect_rate_limit_banner
from duckai_harness.models import ChatCompletionRequest, ChatMessage
from duckai_harness.rate_limiter import CircuitBreaker, SingleFlightRateLimiter


class MockDriver:
    def __init__(
        self,
        chunks: list[str] | None = None,
        error: Exception | None = None,
        fail_once_error: Exception | None = None,
    ) -> None:
        self.chunks = chunks or ["Hello ", "world!"]
        self.error = error
        self.fail_once_error = fail_once_error
        self.calls: list[str] = []
        self.closed = False
        self.close_count = 0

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
        if self.fail_once_error is not None and len(self.calls) == 1:
            raise self.fail_once_error
        if self.error is not None:
            raise self.error
        for chunk in self.chunks:
            yield chunk

    async def aclose(self) -> None:
        self.closed = True
        self.close_count += 1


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


def test_circuit_breaker_honors_longer_upstream_retry_after() -> None:
    driver = MockDriver(
        error=RateLimitError("HTTP 429", status_code=429, retry_after_s=600.0),
    )
    breaker = CircuitBreaker(cooldown_s=120.0)
    adapter = DuckAIBrowserAdapter(
        driver=driver,
        rate_limiter=SingleFlightRateLimiter(min_interval_s=0.0),
        circuit_breaker=breaker,
    )

    with pytest.raises(RateLimitError):
        asyncio.run(adapter.complete(_make_request("First")))
    assert breaker.state().remaining_cooldown_s > 500.0


def test_browser_disconnect_restarts_once_and_recovers() -> None:
    driver = MockDriver(
        chunks=["Recovered ", "cleanly!"],
        fail_once_error=ProviderError(
            "Page closed",
            status_code=503,
            code="browser_disconnected",
        ),
    )
    adapter = DuckAIBrowserAdapter(
        driver=driver,
        rate_limiter=SingleFlightRateLimiter(min_interval_s=0.0),
    )

    resp = asyncio.run(adapter.complete(_make_request("Hello")))
    assert resp.choices[0].message["content"] == "Recovered cleanly!"
    assert driver.close_count == 1
    assert len(driver.calls) == 2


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


def test_ensure_secure_profile_dir_sets_0700_on_posix(tmp_path: Path) -> None:
    profile = tmp_path / "profile"
    ensure_secure_profile_dir(profile)
    assert profile.exists()
    if os.name == "posix":
        mode = stat.S_IMODE(profile.stat().st_mode)
        assert mode == 0o700


def test_detect_stale_lockfiles_cleans_dead_local_pid_only(tmp_path: Path) -> None:
    if os.name != "posix":
        pytest.skip("Symlink PID lockfiles are POSIX-specific")

    hostname = socket.gethostname()
    lock = tmp_path / "SingletonLock"
    sock = tmp_path / "SingletonSocket"
    sock.write_text("", encoding="utf-8")

    # Use a PID that almost certainly does not exist.
    dead_pid = 999999
    lock.symlink_to(f"{hostname}-{dead_pid}")

    stale = detect_stale_lockfiles(tmp_path, cleanup=True)
    assert "SingletonLock" in stale
    assert "SingletonSocket" in stale
    assert not lock.exists()
    assert not sock.exists()

    # Live current process lockfile must never be removed.
    lock.symlink_to(f"{hostname}-{os.getpid()}")
    assert detect_stale_lockfiles(tmp_path, cleanup=True) == []
    assert lock.is_symlink()
