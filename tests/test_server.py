"""Integration tests for the FastAPI loopback server and CLI diagnostics."""

from __future__ import annotations

import json
from collections.abc import AsyncIterator

import pytest
from fastapi.testclient import TestClient

from duckai_harness.__main__ import redact_sensitive, run_doctor
from duckai_harness.adapter import RateLimitError
from duckai_harness.config import Settings, validate_loopback_host
from duckai_harness.duckai_adapter import DuckAIBrowserAdapter
from duckai_harness.rate_limiter import CircuitBreaker, SingleFlightRateLimiter
from duckai_harness.server import create_app

LOCAL_BASE_URL = "http://127.0.0.1"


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
    assert validate_loopback_host("[::1]") == "::1"


def test_browser_profile_directory_can_be_configured(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DUCKAI_BROWSER_PROFILE_DIR", "/tmp/duckai-test-profile")
    settings = Settings.from_env()
    assert settings.browser_profile_dir == "/tmp/duckai-test-profile"


def test_health_readyz_and_models_endpoints() -> None:
    breaker = CircuitBreaker(cooldown_s=60.0)
    adapter = DuckAIBrowserAdapter(driver=ServerMockDriver(), circuit_breaker=breaker)
    app = create_app(settings=Settings(), adapter=adapter)

    with TestClient(app, base_url=LOCAL_BASE_URL) as client:
        health = client.get("/health")
        assert health.status_code == 200
        assert health.headers["x-content-type-options"] == "nosniff"
        assert health.headers["cache-control"] == "no-store"
        assert health.headers["x-request-id"].startswith("req-")
        body = health.json()
        assert body["status"] == "ok"
        assert body["loopback_only"] is True
        assert body["single_flight"] is True
        assert body["native_tool_calling"] is False

        assert client.get("/healthz").status_code == 200
        assert client.get("/readyz").status_code == 200

        breaker.trip("http_429")
        ready_open = client.get("/readyz")
        assert ready_open.status_code == 503
        assert "Retry-After" in ready_open.headers
        assert ready_open.json()["ready"] is False

        models = client.get("/v1/models")
        assert models.status_code == 200
        model_ids = [m["id"] for m in models.json()["data"]]
        assert "gpt-4o-mini" in model_ids


def test_host_and_origin_security_guards() -> None:
    adapter = DuckAIBrowserAdapter(driver=ServerMockDriver())
    app = create_app(settings=Settings(), adapter=adapter)

    with TestClient(app, base_url=LOCAL_BASE_URL) as client:
        bad_host = client.get("/health", headers={"Host": "evil.example:8080"})
        assert bad_host.status_code == 403
        assert bad_host.json()["error"]["code"] == "invalid_host_header"

        bad_origin = client.post(
            "/v1/chat/completions",
            headers={"Origin": "https://evil.example"},
            json={"model": "gpt-4o-mini", "messages": [{"role": "user", "content": "Hi"}]},
        )
        assert bad_origin.status_code == 403
        assert bad_origin.json()["error"]["code"] == "invalid_origin"

        ok_origin = client.post(
            "/v1/chat/completions",
            headers={"Origin": "http://localhost:3000"},
            json={"model": "gpt-4o-mini", "messages": [{"role": "user", "content": "Hi"}]},
        )
        assert ok_origin.status_code == 200


def test_optional_bearer_auth_and_body_size_limit() -> None:
    adapter = DuckAIBrowserAdapter(driver=ServerMockDriver())
    settings = Settings(api_key="local-secret-token", max_request_bytes=120)
    app = create_app(settings=settings, adapter=adapter)

    with TestClient(app, base_url=LOCAL_BASE_URL) as client:
        # Health endpoints stay readable without auth.
        assert client.get("/health").status_code == 200
        assert client.get("/health").json()["auth_enabled"] is True

        # Missing or wrong bearer token rejected with OpenAI error envelope.
        no_auth = client.get("/v1/models")
        assert no_auth.status_code == 401
        assert no_auth.json()["error"]["code"] == "invalid_api_key"

        wrong_auth = client.get("/v1/models", headers={"Authorization": "Bearer wrong"})
        assert wrong_auth.status_code == 401

        ok_auth = client.get("/v1/models", headers={"Authorization": "Bearer local-secret-token"})
        assert ok_auth.status_code == 200

        # Oversized body rejected with HTTP 413.
        too_big = client.post(
            "/v1/chat/completions",
            headers={"Authorization": "Bearer local-secret-token"},
            json={
                "model": "gpt-4o-mini",
                "messages": [{"role": "user", "content": "x" * 300}],
            },
        )
        assert too_big.status_code == 413
        assert too_big.json()["error"]["code"] == "request_too_large"


def test_validation_error_uses_openai_envelope() -> None:
    adapter = DuckAIBrowserAdapter(driver=ServerMockDriver())
    app = create_app(settings=Settings(), adapter=adapter)

    with TestClient(app, base_url=LOCAL_BASE_URL) as client:
        resp = client.post("/v1/chat/completions", json={"model": "gpt-4o-mini", "messages": []})
        assert resp.status_code == 400
        err = resp.json()["error"]
        assert err["type"] == "invalid_request_error"
        assert err["code"] == "validation_error"
        assert err["param"] == "messages"


def test_chat_completions_non_streaming_and_streaming() -> None:
    adapter = DuckAIBrowserAdapter(
        driver=ServerMockDriver(chunks=["Stream ", "works!"]),
        rate_limiter=SingleFlightRateLimiter(min_interval_s=0.0),
    )
    app = create_app(settings=Settings(), adapter=adapter)

    with TestClient(app, base_url=LOCAL_BASE_URL) as client:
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
    with TestClient(ok_app, base_url=LOCAL_BASE_URL) as client:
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
    with TestClient(limited_app, base_url=LOCAL_BASE_URL) as client:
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


def test_redaction_and_doctor_self_check(capsys: pytest.CaptureFixture[str]) -> None:
    fake_bearer = "Authorization: Bearer super_secret_token_12345"
    assert "super_secret_token_12345" not in redact_sensitive(fake_bearer)
    assert "[REDACTED]" in redact_sensitive(fake_bearer)

    fake_key = "sk-" + "A1B2C3D4E5F6G7H8I9J0"
    assert fake_key not in redact_sensitive(f"key={fake_key}")

    fake_proj_key = "sk-proj-" + "AbCdEf_123456-xyz"
    assert fake_proj_key not in redact_sensitive(f"key={fake_proj_key}")

    fake_cookie = "Cookie: session=super_private_cookie_value"
    assert "super_private_cookie_value" not in redact_sensitive(fake_cookie)
    assert "[REDACTED]" in redact_sensitive(fake_cookie)

    rc = run_doctor(Settings(provider="fallback"))
    assert rc == 0
    out = capsys.readouterr().out
    assert "Loopback bind host: 127.0.0.1:8080" in out
    assert "[PASS]" in out
