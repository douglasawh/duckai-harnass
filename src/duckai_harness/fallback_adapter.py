"""Drop-in OpenAI-compatible API fallback adapter (Ollama, OpenRouter, Groq, LiteLLM).

Used side-by-side in the classroom to contrast a real API provider (native tool
calling, exact tokenizer usage counts, structured JSON errors) against a
consumer web-UI bridge like DuckAIBrowserAdapter.
"""

from __future__ import annotations

import json
import logging
from collections.abc import AsyncIterator
from typing import Any

import httpx

from duckai_harness.adapter import ProviderError, RateLimitError
from duckai_harness.models import (
    ChatCompletionRequest,
    ChatCompletionResponse,
    ModelCard,
)
from duckai_harness.rate_limiter import TRIGGER_STATUS_CODES

logger = logging.getLogger(__name__)


class OpenAICompatFallbackAdapter:
    """Thin async proxy to any OpenAI-compatible ``/v1`` endpoint."""

    name = "fallback"

    def __init__(
        self,
        *,
        base_url: str = "http://127.0.0.1:11434/v1",
        api_key: str = "",
        default_model: str = "llama3.2",
        timeout_s: float = 60.0,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        self._base_url = base_url.rstrip("/")
        self._api_key = api_key
        self._default_model = default_model
        self._timeout_s = timeout_s
        self._owns_client = client is None
        self._client = client or httpx.AsyncClient(timeout=timeout_s)

    def _headers(self) -> dict[str, str]:
        headers = {"Content-Type": "application/json"}
        if self._api_key:
            headers["Authorization"] = f"Bearer {self._api_key}"
        return headers

    def _payload(self, request: ChatCompletionRequest, *, stream: bool) -> dict[str, Any]:
        payload = request.model_dump(exclude_none=True)
        payload["model"] = request.model or self._default_model
        payload["stream"] = stream
        return payload

    def _raise_for_upstream(self, response: httpx.Response) -> None:
        if response.status_code < 400:
            return
        if response.status_code in TRIGGER_STATUS_CODES:
            raise RateLimitError(
                f"Fallback upstream returned HTTP {response.status_code}.",
                status_code=response.status_code,
            )
        raise ProviderError(
            f"Fallback upstream returned HTTP {response.status_code}.",
            status_code=response.status_code,
            error_type="upstream_error",
        )

    async def list_models(self) -> list[ModelCard]:
        response = await self._client.get(
            f"{self._base_url}/models",
            headers=self._headers(),
        )
        self._raise_for_upstream(response)
        body = response.json()
        items = body.get("data", []) if isinstance(body, dict) else []
        return [
            ModelCard(
                id=str(item.get("id", self._default_model)),
                owned_by=str(item.get("owned_by", "fallback-upstream")),
            )
            for item in items
        ]

    async def complete(self, request: ChatCompletionRequest) -> ChatCompletionResponse:
        payload = self._payload(request, stream=False)
        response = await self._client.post(
            f"{self._base_url}/chat/completions",
            headers=self._headers(),
            json=payload,
        )
        self._raise_for_upstream(response)
        data = response.json()
        logger.info(
            "Proxied request (provider=%s model=%s messages=%d tools=%s)",
            self.name,
            payload["model"],
            len(request.messages),
            bool(request.tools or request.functions),
        )
        return ChatCompletionResponse.model_validate(data)

    async def stream(self, request: ChatCompletionRequest) -> AsyncIterator[dict[str, Any]]:
        payload = self._payload(request, stream=True)
        async with self._client.stream(
            "POST",
            f"{self._base_url}/chat/completions",
            headers=self._headers(),
            json=payload,
        ) as response:
            self._raise_for_upstream(response)
            async for line in response.aiter_lines():
                stripped = line.strip()
                if not stripped or not stripped.startswith("data:"):
                    continue
                data_part = stripped[len("data:") :].strip()
                if data_part == "[DONE]":
                    return
                yield json.loads(data_part)

    def health_metadata(self) -> dict[str, Any]:
        return {
            "provider": self.name,
            "base_url": self._base_url,
            "native_tool_calling": True,
            "usage_tokens_estimated": False,
        }

    async def aclose(self) -> None:
        if self._owns_client:
            await self._client.aclose()
