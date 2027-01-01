"""Playwright-backed Duck.ai consumer UI adapter with strict limit compliance.

Key safeguards:
- Single-flight execution via ``SingleFlightRateLimiter`` (`asyncio.Semaphore(1)`).
- Polite minimum spacing (with optional jitter) between requests.
- Immediate fail-fast circuit breaker on HTTP 418 / 429 or UI limit banners.
- Honest HTTP 400 ``unsupported_feature`` when ``tools`` or ``functions`` are passed.
- Zero prompt/cookie/token logging, zero proxy rotation, zero limit-bypass retries.
"""

from __future__ import annotations

import asyncio
import logging
import os
import socket
import time
import uuid
from collections.abc import AsyncIterator, Callable
from pathlib import Path
from typing import Any, Protocol

from duckai_harness.adapter import (
    ProviderError,
    RateLimitError,
    UnsupportedFeatureError,
)
from duckai_harness.duckai_selectors import (
    ACCEPT_TERMS_SELECTORS,
    ASSISTANT_MESSAGE_SELECTORS,
    DUCKAI_URL,
    PROMPT_INPUT_SELECTORS,
    SUPPORTED_MODEL_IDS,
    detect_rate_limit_banner,
)
from duckai_harness.models import (
    ChatCompletionChoice,
    ChatCompletionRequest,
    ChatCompletionResponse,
    ModelCard,
    make_sse_chunk,
)
from duckai_harness.rate_limiter import (
    TRIGGER_STATUS_CODES,
    CircuitBreaker,
    CircuitOpenError,
    SingleFlightRateLimiter,
    parse_retry_after,
)
from duckai_harness.transcript import estimate_usage, serialize_transcript

logger = logging.getLogger(__name__)

_CHROMIUM_LOCK_NAMES = ("SingletonLock", "SingletonSocket", "SingletonCookie")


def ensure_secure_profile_dir(profile_dir: Path) -> None:
    """Create the browser profile directory with owner-only permissions on POSIX."""
    profile_dir.mkdir(parents=True, exist_ok=True)
    if os.name == "posix":
        os.chmod(profile_dir, 0o700)


def _is_pid_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return False
    return True


def detect_stale_lockfiles(profile_dir: Path, *, cleanup: bool = False) -> list[str]:
    """Identify Chromium singleton lockfiles whose local owner PID is no longer alive.

    Never removes lockfiles belonging to a live process or a different hostname.
    """
    stale: list[str] = []
    if not profile_dir.exists():
        return stale

    lock_path = profile_dir / "SingletonLock"
    if not lock_path.is_symlink():
        return stale

    try:
        target = os.readlink(lock_path)
    except OSError:
        return stale

    if "-" not in target:
        return stale
    host_part, pid_part = target.rsplit("-", 1)
    if host_part != socket.gethostname():
        return stale
    try:
        pid = int(pid_part)
    except ValueError:
        return stale

    if not _is_pid_alive(pid):
        for name in _CHROMIUM_LOCK_NAMES:
            candidate = profile_dir / name
            if candidate.exists() or candidate.is_symlink():
                stale.append(name)
                if cleanup:
                    candidate.unlink(missing_ok=True)
    return stale


class BrowserDriver(Protocol):
    """Minimal seam around Playwright so unit tests can mock the UI cleanly."""

    async def start(self) -> None: ...

    async def send_prompt(
        self,
        prompt: str,
        *,
        model: str,
        timeout_s: float,
    ) -> AsyncIterator[str]: ...

    async def aclose(self) -> None: ...


class PlaywrightDuckAIDriver:
    """Real Playwright browser driver targeting https://duck.ai/."""

    def __init__(
        self,
        *,
        headless: bool = True,
        profile_dir: str | Path | None = None,
        url: str = DUCKAI_URL,
    ) -> None:
        self._headless = headless
        self._profile_dir = Path(profile_dir or "~/.duckai-harness/browser-profile").expanduser()
        self._url = url
        self._playwright: Any = None
        self._context: Any = None
        self._page: Any = None
        self._last_http_status: int | None = None
        self._last_retry_after_s: float | None = None
        self._disconnected = False

    @property
    def is_ready(self) -> bool:
        if self._page is None or self._disconnected:
            return False
        is_closed = getattr(self._page, "is_closed", None)
        if callable(is_closed):
            return not bool(is_closed())
        return True

    async def start(self) -> None:
        if self.is_ready:
            return
        if self._page is not None or self._context is not None or self._playwright is not None:
            await self.aclose()

        try:
            from playwright.async_api import async_playwright
        except ImportError as exc:
            raise ProviderError(
                "Playwright is not installed. Install optional dependencies with: "
                "pip install -e '.[playwright]' && playwright install chromium",
                status_code=503,
                error_type="server_error",
                code="playwright_not_installed",
            ) from exc

        ensure_secure_profile_dir(self._profile_dir)
        stale_locks = detect_stale_lockfiles(self._profile_dir, cleanup=True)
        if stale_locks:
            logger.warning(
                "Removed stale Chromium lockfile(s) from profile directory: %s",
                ", ".join(stale_locks),
            )

        self._playwright = await async_playwright().start()
        self._disconnected = False
        # A persistent context keeps Duck.ai cookies and local storage across restarts.
        # The user can launch once with headless=False to complete any interactive login.
        try:
            self._context = await self._playwright.chromium.launch_persistent_context(
                user_data_dir=str(self._profile_dir),
                headless=self._headless,
            )
            self._page = (
                self._context.pages[0] if self._context.pages else await self._context.new_page()
            )
            self._page.on("response", self._on_response)
            self._page.on("close", self._on_disconnect)
            if hasattr(self._context, "on"):
                self._context.on("close", self._on_disconnect)
            await self._page.goto(self._url, wait_until="domcontentloaded")
            await self._dismiss_terms_if_present()
        except ProviderError:
            await self.aclose()
            raise
        except Exception as exc:
            await self.aclose()
            raise ProviderError(
                "Failed to launch or navigate Duck.ai browser session.",
                status_code=502,
                code="upstream_network_error",
            ) from exc

    def _on_response(self, response: Any) -> None:
        status = getattr(response, "status", None)
        if status in TRIGGER_STATUS_CODES:
            self._last_http_status = status
            headers = getattr(response, "headers", None)
            retry_header = None
            if isinstance(headers, dict):
                retry_header = headers.get("retry-after") or headers.get("Retry-After")
            if retry_header is not None:
                self._last_retry_after_s = parse_retry_after(str(retry_header), default_s=300.0)

    def _on_disconnect(self, *_args: Any) -> None:
        self._disconnected = True

    async def _dismiss_terms_if_present(self) -> None:
        for selector in ACCEPT_TERMS_SELECTORS:
            locator = self._page.locator(selector).first
            if await locator.count() > 0 and await locator.is_visible():
                await locator.click()
                break

    async def _find_prompt_input(self) -> Any:
        for selector in PROMPT_INPUT_SELECTORS:
            locator = self._page.locator(selector).first
            if await locator.count() > 0 and await locator.is_visible():
                return locator
        raise ProviderError(
            "Could not locate Duck.ai prompt input element; update duckai_selectors.py.",
            status_code=502,
            code="selector_not_found",
        )

    async def _read_latest_assistant_text(self) -> str:
        for selector in ASSISTANT_MESSAGE_SELECTORS:
            locator = self._page.locator(selector)
            count = await locator.count()
            if count > 0:
                return (await locator.nth(count - 1).inner_text()).strip()
        return ""

    async def _check_upstream_limits(self) -> None:
        if self._last_http_status in TRIGGER_STATUS_CODES:
            status = self._last_http_status
            retry_after = self._last_retry_after_s
            self._last_http_status = None
            self._last_retry_after_s = None
            raise RateLimitError(
                f"Upstream Duck.ai returned HTTP {status}; halting immediately.",
                status_code=status,
                retry_after_s=retry_after if retry_after is not None else 300.0,
            )
        if not self.is_ready:
            raise ProviderError(
                "Duck.ai browser page closed or disconnected.",
                status_code=503,
                error_type="server_error",
                code="browser_disconnected",
            )
        body_text = await self._page.locator("body").inner_text()
        banner = detect_rate_limit_banner(body_text)
        if banner:
            raise RateLimitError(
                f"Detected Duck.ai UI usage-limit banner ({banner!r}); halting immediately.",
                status_code=429,
            )

    async def send_prompt(
        self,
        prompt: str,
        *,
        model: str,
        timeout_s: float,
    ) -> AsyncIterator[str]:
        del model  # UI model selection is optional and decoupled in this teaching version.
        await self.start()
        self._last_http_status = None
        self._last_retry_after_s = None
        await self._check_upstream_limits()

        box = await self._find_prompt_input()
        previous = await self._read_latest_assistant_text()
        try:
            await box.fill(prompt)
            await box.press("Enter")
        except Exception as exc:
            self._disconnected = True
            raise ProviderError(
                "Duck.ai browser page closed or disconnected while sending prompt.",
                status_code=503,
                error_type="server_error",
                code="browser_disconnected",
            ) from exc

        deadline = time.monotonic() + timeout_s
        emitted = ""
        stable_ticks = 0

        while time.monotonic() < deadline:
            await asyncio.sleep(0.35)
            await self._check_upstream_limits()
            try:
                current = await self._read_latest_assistant_text()
            except Exception as exc:
                self._disconnected = True
                raise ProviderError(
                    "Duck.ai browser page closed or disconnected while reading response.",
                    status_code=503,
                    error_type="server_error",
                    code="browser_disconnected",
                ) from exc
            if not current or current == previous:
                continue
            if current.startswith(emitted):
                delta = current[len(emitted) :]
                if delta:
                    emitted = current
                    stable_ticks = 0
                    yield delta
                else:
                    stable_ticks += 1
                    if stable_ticks >= 4:
                        return
            else:
                emitted = current
                stable_ticks = 0
                yield current

        raise ProviderError(
            "Timed out waiting for Duck.ai UI response to finish.",
            status_code=504,
            code="upstream_timeout",
        )

    async def aclose(self) -> None:
        if self._context is not None:
            try:
                await self._context.close()
            except Exception:
                logger.debug("Ignored error closing browser context", exc_info=True)
            self._context = None
        if self._playwright is not None:
            try:
                await self._playwright.stop()
            except Exception:
                logger.debug("Ignored error stopping Playwright", exc_info=True)
            self._playwright = None
        self._page = None
        self._disconnected = False


class DuckAIBrowserAdapter:
    """OpenAI-compatible adapter wrapping Duck.ai's browser UI responsibly."""

    name = "duckai"

    def __init__(
        self,
        *,
        driver: BrowserDriver | None = None,
        rate_limiter: SingleFlightRateLimiter | None = None,
        circuit_breaker: CircuitBreaker | None = None,
        default_model: str = "gpt-4o-mini",
        request_timeout_s: float = 60.0,
        headless: bool = True,
        browser_profile_dir: str = "~/.duckai-harness/browser-profile",
        driver_factory: Callable[[], BrowserDriver] | None = None,
    ) -> None:
        if driver is not None:
            self._driver = driver
        elif driver_factory is not None:
            self._driver = driver_factory()
        else:
            self._driver = PlaywrightDuckAIDriver(
                headless=headless, profile_dir=browser_profile_dir
            )
        self._rate_limiter = rate_limiter or SingleFlightRateLimiter(min_interval_s=3.0)
        self._circuit_breaker = circuit_breaker or CircuitBreaker(cooldown_s=300.0)
        self._default_model = default_model
        self._request_timeout_s = request_timeout_s
        self._last_error_code: str | None = None

    @property
    def circuit_breaker(self) -> CircuitBreaker:
        return self._circuit_breaker

    @property
    def rate_limiter(self) -> SingleFlightRateLimiter:
        return self._rate_limiter

    def _validate_request(self, request: ChatCompletionRequest) -> None:
        if request.uses_tool_calling:
            param = "tools" if request.tools or request.tool_choice is not None else "functions"
            raise UnsupportedFeatureError(
                "Duck.ai's consumer web UI does not support native OpenAI tool/function calling. "
                "Switch to DUCKAI_PROVIDER=fallback with an API provider (Ollama, OpenRouter, "
                "Groq, or LiteLLM) for tool calling.",
                param=param,
            )

    def _check_breaker_or_raise(self) -> None:
        try:
            self._circuit_breaker.check()
        except CircuitOpenError as exc:
            raise RateLimitError(
                str(exc), status_code=429, retry_after_s=exc.retry_after_s
            ) from exc

    async def list_models(self) -> list[ModelCard]:
        return [ModelCard(id=model_id, owned_by="duckai-ui") for model_id in SUPPORTED_MODEL_IDS]

    async def _run_driver_stream(self, prompt: str, model: str) -> AsyncIterator[str]:
        """Run one prompt with a single local-only restart on browser_disconnected.

        Never retries HTTP 418/429 or UI usage-limit errors.
        """
        for attempt in range(2):
            emitted_any = False
            try:
                async for delta in self._driver.send_prompt(
                    prompt,
                    model=model,
                    timeout_s=self._request_timeout_s,
                ):
                    emitted_any = True
                    yield delta
                self._last_error_code = None
                return
            except RateLimitError as exc:
                self._last_error_code = exc.code
                cooldown = max(self._circuit_breaker.cooldown_s, exc.retry_after_s)
                self._circuit_breaker.trip(
                    reason=f"http_{exc.status_code}",
                    cooldown_override_s=cooldown,
                )
                logger.warning(
                    "Circuit breaker tripped (provider=%s status=%s cooldown_s=%.1f)",
                    self.name,
                    exc.status_code,
                    self._circuit_breaker.state().remaining_cooldown_s,
                )
                raise
            except ProviderError as exc:
                self._last_error_code = exc.code
                if exc.code == "browser_disconnected" and not emitted_any and attempt == 0:
                    logger.warning("Browser disconnected before response; restarting session once")
                    await self._driver.aclose()
                    continue
                raise

    async def complete(self, request: ChatCompletionRequest) -> ChatCompletionResponse:
        self._validate_request(request)
        self._check_breaker_or_raise()

        model = request.model or self._default_model
        prompt = serialize_transcript(request.messages)
        if not prompt:
            raise ProviderError("Request messages contained no text content.", status_code=400)

        parts: list[str] = []
        async with self._rate_limiter.acquire():
            self._check_breaker_or_raise()
            async for delta in self._run_driver_stream(prompt, model):
                parts.append(delta)

        content = "".join(parts)
        logger.info(
            "Completed request (provider=%s model=%s messages=%d est_completion_tokens=%d)",
            self.name,
            model,
            len(request.messages),
            max(0, len(content) // 4),
        )
        return ChatCompletionResponse(
            model=model,
            choices=[
                ChatCompletionChoice(
                    index=0,
                    message={"role": "assistant", "content": content},
                    finish_reason="stop",
                )
            ],
            usage=estimate_usage(prompt, content),
        )

    async def stream(self, request: ChatCompletionRequest) -> AsyncIterator[dict[str, Any]]:
        self._validate_request(request)
        self._check_breaker_or_raise()

        model = request.model or self._default_model
        prompt = serialize_transcript(request.messages)
        if not prompt:
            raise ProviderError("Request messages contained no text content.", status_code=400)

        completion_id = f"chatcmpl-{uuid.uuid4().hex[:12]}"
        created = int(time.time())

        async with self._rate_limiter.acquire():
            self._check_breaker_or_raise()
            yield make_sse_chunk(completion_id, created, model, delta={"role": "assistant"})
            total_chars = 0
            async for delta in self._run_driver_stream(prompt, model):
                total_chars += len(delta)
                yield make_sse_chunk(completion_id, created, model, delta={"content": delta})
            yield make_sse_chunk(completion_id, created, model, delta={}, finish_reason="stop")
            logger.info(
                "Streamed request (provider=%s model=%s messages=%d est_completion_tokens=%d)",
                self.name,
                model,
                len(request.messages),
                max(0, total_chars // 4),
            )

    def health_metadata(self) -> dict[str, Any]:
        breaker = self._circuit_breaker.state()
        driver_ready = getattr(self._driver, "is_ready", True)
        return {
            "provider": self.name,
            "single_flight": True,
            "in_flight": self._rate_limiter.is_busy,
            "min_request_interval_s": self._rate_limiter.min_interval_s,
            "request_jitter_s": self._rate_limiter.jitter_s,
            "session_ready": bool(driver_ready) and not breaker.is_open,
            "last_error_code": self._last_error_code,
            "native_tool_calling": False,
            "usage_tokens_estimated": True,
            "circuit_breaker": {
                "is_open": breaker.is_open,
                "reason": breaker.reason,
                "remaining_cooldown_s": breaker.remaining_cooldown_s,
                "trip_count": breaker.trip_count,
            },
        }

    async def aclose(self) -> None:
        await self._driver.aclose()
