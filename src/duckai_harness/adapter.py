"""ProviderAdapter protocol and typed domain exceptions."""

from __future__ import annotations

from collections.abc import AsyncIterator
from typing import Any, Protocol, runtime_checkable

from duckai_harness.models import ChatCompletionRequest, ChatCompletionResponse, ModelCard


class ProviderError(RuntimeError):
    """Base error raised by provider adapters with an HTTP status code."""

    def __init__(
        self,
        message: str,
        *,
        status_code: int = 502,
        error_type: str = "provider_error",
        code: str | None = None,
        param: str | None = None,
    ) -> None:
        super().__init__(message)
        self.message = message
        self.status_code = status_code
        self.error_type = error_type
        self.code = code
        self.param = param


class UnsupportedFeatureError(ProviderError):
    """Raised honestly with HTTP 400 when a requested feature is unavailable."""

    def __init__(self, message: str, *, param: str | None = "tools") -> None:
        super().__init__(
            message,
            status_code=400,
            error_type="invalid_request_error",
            code="unsupported_feature",
            param=param,
        )


class RateLimitError(ProviderError):
    """Raised on HTTP 418 / 429 or UI rate-limit banners after tripping the breaker."""

    def __init__(
        self,
        message: str,
        *,
        status_code: int = 429,
        retry_after_s: float = 300.0,
    ) -> None:
        super().__init__(
            message,
            status_code=status_code,
            error_type="rate_limit_error",
            code="rate_limit_exceeded",
        )
        self.retry_after_s = max(0.0, retry_after_s)


@runtime_checkable
class ProviderAdapter(Protocol):
    """Common interface implemented by both the Duck.ai UI bridge and API fallback."""

    name: str

    async def list_models(self) -> list[ModelCard]:
        """Return models supported by this provider."""

    async def complete(self, request: ChatCompletionRequest) -> ChatCompletionResponse:
        """Execute a non-streaming chat completion."""

    def stream(self, request: ChatCompletionRequest) -> AsyncIterator[dict[str, Any]]:
        """Yield OpenAI-compatible ``chat.completion.chunk`` payload dicts."""

    def health_metadata(self) -> dict[str, Any]:
        """Return non-sensitive diagnostic state for GET /health."""

    async def aclose(self) -> None:
        """Release underlying browser or HTTP client resources."""
