"""Integration tests for the FastAPI loopback server."""

from __future__ import annotations

import json
from collections.abc import AsyncIterator

import pytest
from fastapi.testclient import TestClient

from duckai_harness.adapter import RateLimitError
from duckai_harness.config import Settings, validate_loopback_host
from duckai_harness.duckai_adapter import DuckAIBrowserAdapter
from duckai_harness.rate_limiter import CircuitBreaker, SingleFlightRateLimiter
from duckai_harness.server import create_app


class ServerMockDriver:
    def __init__(self, *, chunks: list[str] | None = None, status_error: int | None = None) -> None:
        self.chunks = chunks or ["Hello ", "from ", "harness!"]
        self.status_error = status_error

    async def start(self) -> None:
        return None

    async def send_prompt(
        self,
        prompt: str,
        *,
        model: str,
        timeout_s: float,
    ) -> AsyncIterator[str]:
        del prompt, model, timeout_s
        if self.status_error is not None:
            raise RateLimitError(
                f"Upstream HTTP {self.status_error}",
                status_code=self.status_error,
            )
        for chunk in self.chunks:
            yield chunk

    async def aclose(self) -> None:
        return None


def test_non_loopback_host_rejected() -> None:
    with pytest.raises(ValueError, match="non-loopback"):
        validate_loopback_host("0.0.0.0")
    with pytest.raises(ValueError, match="non-loopback"):
        Settings(host="192.168.1.5")


def test_browser_profile_directory_can_be_configured(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DUCKAI_BROWSER_PROFILE_DIR", "/tmp/duckai-test-profile")
    settings = Settings.from_env()
    assert settings.browser_profile_dir == "/tmp/duckai-test-profile"


def test_health_and_models_endpoints() -> None:
    adapter = DuckAIBrowserAdapter(driver=ServerMockDriver())
    app = create_app(settings=Settings(), adapter=adapter)

    with TestClient(app) as client:
        health = client.get("/health")
        assert health.status_code == 200
        body = health.json()
        assert body["status"] == "ok"
        assert body["loopback_only"] is True
        assert body["single_flight"] is True
        assert body["native_tool_calling"] is False

        models = client.get("/v1/models")
        assert models.status_code == 200
        model_ids = [m["id"] for m in models.json()["data"]]
        assert "gpt-4o-mini" in model_ids


def test_chat_completions_non_streaming_and_streaming() -> None:
    adapter = DuckAIBrowserAdapter(
        driver=ServerMockDriver(chunks=["Stream ", "works!"]),
        rate_limiter=SingleFlightRateLimiter(min_interval_s=0.0),
    )
    app = create_app(settings=Settings(), adapter=adapter)

    with TestClient(app) as client:
        sync_resp = client.post(
            "/v1/chat/completions",
            json={"model": "gpt-4o-mini", "messages": [{"role": "user", "content": "Hi"}]},
        )
        assert sync_resp.status_code == 200
        assert sync_resp.json()["choices"][0]["message"]["content"] == "Stream works!"
        assert sync_resp.json()["usage"]["estimated"] is True

        with client.stream(
            "POST",
            "/v1/chat/completions",
            json={
                "model": "gpt-4o-mini",
                "stream": True,
                "messages": [{"role": "user", "content": "Hi"}],
            },
        ) as sse_resp:
            assert sse_resp.status_code == 200
            lines = [
                line.strip()[len("data: ") :]
                for line in sse_resp.iter_lines()
                if line.strip().startswith("data: ")
            ]
        assert lines[-1] == "[DONE]"
        deltas = [json.loads(item)["choices"][0]["delta"] for item in lines[:-1]]
        text = "".join(d.get("content", "") for d in deltas)
        assert text == "Stream works!"


def test_chat_completions_maps_tools_to_400_and_418_to_418() -> None:
    ok_app = create_app(
        settings=Settings(),
        adapter=DuckAIBrowserAdapter(driver=ServerMockDriver()),
    )
    with TestClient(ok_app) as client:
        resp = client.post(
            "/v1/chat/completions",
            json={
                "model": "gpt-4o-mini",
                "stream": True,
                "messages": [{"role": "user", "content": "Call tool"}],
                "tools": [{"type": "function", "function": {"name": "ping"}}],
            },
        )
        assert resp.status_code == 400
        assert resp.json()["error"]["code"] == "unsupported_feature"

    limited_app = create_app(
        settings=Settings(),
        adapter=DuckAIBrowserAdapter(
            driver=ServerMockDriver(status_error=418),
            rate_limiter=SingleFlightRateLimiter(min_interval_s=0.0),
            circuit_breaker=CircuitBreaker(cooldown_s=60.0),
        ),
    )
    with TestClient(limited_app) as client:
        first = client.post(
            "/v1/chat/completions",
            json={"model": "gpt-4o-mini", "messages": [{"role": "user", "content": "Hi"}]},
        )
        assert first.status_code == 418
        second = client.post(
            "/v1/chat/completions",
            json={"model": "gpt-4o-mini", "messages": [{"role": "user", "content": "Again"}]},
        )
        assert second.status_code == 429
        assert "Retry-After" in second.headers
