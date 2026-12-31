"""FastAPI OpenAI-compatible loopback server for duckai-harness."""

from __future__ import annotations

import json
import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI
from fastapi.responses import JSONResponse, StreamingResponse

from duckai_harness.adapter import ProviderAdapter, ProviderError, RateLimitError
from duckai_harness.config import Settings
from duckai_harness.duckai_adapter import DuckAIBrowserAdapter
from duckai_harness.fallback_adapter import OpenAICompatFallbackAdapter
from duckai_harness.models import (
    ChatCompletionRequest,
    ModelListResponse,
    build_error_payload,
)
from duckai_harness.rate_limiter import CircuitBreaker, SingleFlightRateLimiter

logger = logging.getLogger(__name__)


def build_default_adapter(settings: Settings) -> ProviderAdapter:
    """Instantiate the configured provider adapter."""
    if settings.provider == "fallback":
        return OpenAICompatFallbackAdapter(
            base_url=settings.fallback_base_url,
            api_key=settings.fallback_api_key,
            default_model=settings.fallback_model,
            timeout_s=settings.request_timeout_s,
        )
    return DuckAIBrowserAdapter(
        rate_limiter=SingleFlightRateLimiter(min_interval_s=settings.min_request_interval_s),
        circuit_breaker=CircuitBreaker(cooldown_s=settings.circuit_breaker_cooldown_s),
        default_model=settings.default_model,
        request_timeout_s=settings.request_timeout_s,
        headless=settings.headless,
        browser_profile_dir=settings.browser_profile_dir,
    )


def _error_response(exc: ProviderError) -> JSONResponse:
    headers: dict[str, str] = {}
    if isinstance(exc, RateLimitError) and exc.retry_after_s > 0:
        headers["Retry-After"] = str(int(round(exc.retry_after_s)))
    return JSONResponse(
        status_code=exc.status_code,
        content=build_error_payload(
            exc.message,
            error_type=exc.error_type,
            code=exc.code,
            param=exc.param,
        ),
        headers=headers,
    )


def create_app(
    *,
    settings: Settings | None = None,
    adapter: ProviderAdapter | None = None,
) -> FastAPI:
    """Create the FastAPI application bound to a single ProviderAdapter."""
    resolved_settings = settings or Settings.from_env()
    resolved_adapter = adapter or build_default_adapter(resolved_settings)

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        logger.info(
            "Starting duckai-harness on %s:%d (provider=%s)",
            resolved_settings.host,
            resolved_settings.port,
            resolved_adapter.name,
        )
        yield
        await resolved_adapter.aclose()

    app = FastAPI(
        title="duckai-harness",
        version="0.1.0",
        description=(
            "Educational, loopback-only OpenAI-compatible API harness for Duck.ai "
            "with strict rate-limit compliance and side-by-side API fallback."
        ),
        lifespan=lifespan,
    )
    app.state.settings = resolved_settings
    app.state.adapter = resolved_adapter

    @app.get("/health")
    async def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "host": resolved_settings.host,
            "loopback_only": True,
            **resolved_adapter.health_metadata(),
        }

    @app.get("/v1/models", response_model=ModelListResponse)
    async def list_models() -> Any:
        try:
            models = await resolved_adapter.list_models()
        except ProviderError as exc:
            return _error_response(exc)
        return ModelListResponse(data=models)

    @app.post("/v1/chat/completions")
    async def chat_completions(request: ChatCompletionRequest) -> Any:
        if not request.stream:
            try:
                completion = await resolved_adapter.complete(request)
            except ProviderError as exc:
                return _error_response(exc)
            return completion.model_dump()

        # Pre-pull first SSE chunk so errors (400 unsupported_feature, 418/429)
        # return proper HTTP status codes before streaming headers are sent.
        stream_iter = resolved_adapter.stream(request)
        try:
            first_chunk = await stream_iter.__anext__()
        except StopAsyncIteration:
            async def empty_sse() -> AsyncIterator[str]:
                yield "data: [DONE]\n\n"

            return StreamingResponse(empty_sse(), media_type="text/event-stream")
        except ProviderError as exc:
            return _error_response(exc)

        async def sse_generator() -> AsyncIterator[str]:
            yield f"data: {json.dumps(first_chunk)}\n\n"
            try:
                async for chunk in stream_iter:
                    yield f"data: {json.dumps(chunk)}\n\n"
            except ProviderError as exc:
                err = build_error_payload(
                    exc.message,
                    error_type=exc.error_type,
                    code=exc.code,
                    param=exc.param,
                )
                yield f"data: {json.dumps(err)}\n\n"
            yield "data: [DONE]\n\n"

        return StreamingResponse(sse_generator(), media_type="text/event-stream")

    return app
