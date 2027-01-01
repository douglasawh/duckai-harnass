"""FastAPI OpenAI-compatible loopback server for duckai-harness."""

from __future__ import annotations

import hmac
import json
import logging
import re
import uuid
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from typing import Any
from urllib.parse import urlsplit

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, Response, StreamingResponse

from duckai_harness.adapter import ProviderAdapter, ProviderError, RateLimitError
from duckai_harness.config import ALLOWED_HOST_HEADERS, LOOPBACK_HOSTS, Settings
from duckai_harness.duckai_adapter import DuckAIBrowserAdapter
from duckai_harness.fallback_adapter import OpenAICompatFallbackAdapter
from duckai_harness.models import (
    ChatCompletionRequest,
    ModelListResponse,
    build_error_payload,
)
from duckai_harness.rate_limiter import CircuitBreaker, SingleFlightRateLimiter

logger = logging.getLogger(__name__)

_SAFE_REQUEST_ID_RE = re.compile(r"^[A-Za-z0-9._-]{1,64}$")
_STATE_CHANGING_METHODS = frozenset({"POST", "PUT", "PATCH", "DELETE"})


def _extract_host_without_port(raw_host: str) -> str:
    value = raw_host.strip().lower()
    if not value:
        return ""
    if value.startswith("["):
        end = value.find("]")
        return value[: end + 1] if end != -1 else value
    if value.count(":") == 1:
        return value.rsplit(":", 1)[0]
    return value


def _is_allowed_host_header(raw_host: str) -> bool:
    host = _extract_host_without_port(raw_host)
    return host in ALLOWED_HOST_HEADERS


def _is_allowed_origin(raw_origin: str) -> bool:
    parsed = urlsplit(raw_origin.strip())
    if parsed.scheme not in {"http", "https"} or not parsed.hostname:
        return False
    return parsed.hostname.lower() in LOOPBACK_HOSTS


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
        rate_limiter=SingleFlightRateLimiter(
            min_interval_s=settings.min_request_interval_s,
            jitter_s=settings.request_jitter_s,
        ),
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


def _json_error(
    status_code: int,
    message: str,
    *,
    error_type: str = "invalid_request_error",
    code: str | None = None,
    param: str | None = None,
    headers: dict[str, str] | None = None,
) -> JSONResponse:
    return JSONResponse(
        status_code=status_code,
        content=build_error_payload(message, error_type=error_type, code=code, param=param),
        headers=headers or {},
    )


def _attach_security_headers(response: Response, request_id: str) -> Response:
    response.headers["X-Request-ID"] = request_id
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["Cache-Control"] = "no-store"
    return response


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
            "Starting duckai-harness on %s:%d (provider=%s auth_enabled=%s)",
            resolved_settings.host,
            resolved_settings.port,
            resolved_adapter.name,
            bool(resolved_settings.api_key),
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

    @app.middleware("http")
    async def security_and_correlation_middleware(
        request: Request, call_next: Callable[[Request], Any]
    ) -> Response:
        incoming_id = request.headers.get("x-request-id", "").strip()
        request_id = (
            incoming_id
            if _SAFE_REQUEST_ID_RE.match(incoming_id)
            else f"req-{uuid.uuid4().hex[:12]}"
        )

        # 1. DNS-rebinding guard: allow only loopback Host headers.
        host_header = request.headers.get("host", "")
        if not _is_allowed_host_header(host_header):
            resp = _json_error(
                403,
                "Rejected non-loopback Host header.",
                error_type="permission_error",
                code="invalid_host_header",
            )
            return _attach_security_headers(resp, request_id)

        # 2. CSRF guard: if Origin is sent on a state-changing request, require loopback.
        if request.method in _STATE_CHANGING_METHODS:
            origin = request.headers.get("origin")
            if origin and not _is_allowed_origin(origin):
                resp = _json_error(
                    403,
                    "Rejected cross-origin request from non-loopback Origin.",
                    error_type="permission_error",
                    code="invalid_origin",
                )
                return _attach_security_headers(resp, request_id)

        # 3. Optional local bearer token auth for /v1/* endpoints.
        if resolved_settings.api_key and request.url.path.startswith("/v1/"):
            auth_header = request.headers.get("authorization", "")
            prefix = "Bearer "
            provided = auth_header[len(prefix) :] if auth_header.startswith(prefix) else ""
            if not provided or not hmac.compare_digest(provided, resolved_settings.api_key):
                resp = _json_error(
                    401,
                    "Missing or invalid Bearer token.",
                    error_type="authentication_error",
                    code="invalid_api_key",
                    headers={"WWW-Authenticate": "Bearer"},
                )
                return _attach_security_headers(resp, request_id)

        # 4. Request body size limit to guard against accidental huge payloads.
        content_length = request.headers.get("content-length")
        if content_length is not None:
            try:
                declared_size = int(content_length)
            except ValueError:
                resp = _json_error(
                    400,
                    "Invalid Content-Length header.",
                    code="invalid_content_length",
                )
                return _attach_security_headers(resp, request_id)
            if declared_size > resolved_settings.max_request_bytes:
                resp = _json_error(
                    413,
                    f"Request body exceeds limit of {resolved_settings.max_request_bytes} bytes.",
                    code="request_too_large",
                )
                return _attach_security_headers(resp, request_id)

        response: Response = await call_next(request)
        return _attach_security_headers(response, request_id)

    @app.exception_handler(RequestValidationError)
    async def validation_exception_handler(
        _request: Request, exc: RequestValidationError
    ) -> JSONResponse:
        errors = exc.errors()
        first = errors[0] if errors else {}
        loc = ".".join(str(part) for part in first.get("loc", ()) if part != "body") or None
        msg = first.get("msg", "Invalid request payload.")
        return _json_error(
            400,
            f"Invalid request: {msg}",
            error_type="invalid_request_error",
            code="validation_error",
            param=loc,
        )

    @app.exception_handler(Exception)
    async def unhandled_exception_handler(_request: Request, _exc: Exception) -> JSONResponse:
        logger.exception("Unhandled server error")
        return _json_error(
            500,
            "Internal server error.",
            error_type="server_error",
            code="internal_error",
        )

    @app.get("/health")
    async def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "host": resolved_settings.host,
            "loopback_only": True,
            "auth_enabled": bool(resolved_settings.api_key),
            **resolved_adapter.health_metadata(),
        }

    @app.get("/healthz")
    async def healthz() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/readyz")
    async def readyz() -> Response:
        meta = resolved_adapter.health_metadata()
        breaker = meta.get("circuit_breaker") if isinstance(meta, dict) else None
        if isinstance(breaker, dict) and breaker.get("is_open"):
            retry_after = max(0.0, float(breaker.get("remaining_cooldown_s", 0.0)))
            headers = {"Retry-After": str(int(round(retry_after)))} if retry_after > 0 else {}
            return JSONResponse(
                status_code=503,
                content={
                    "status": "cooldown",
                    "ready": False,
                    "circuit_breaker": breaker,
                },
                headers=headers,
            )
        return JSONResponse(
            status_code=200,
            content={"status": "ready", "ready": True, "provider": resolved_adapter.name},
        )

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
