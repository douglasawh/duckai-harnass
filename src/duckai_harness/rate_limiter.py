"""Single-flight rate limiting and fail-fast circuit breaker.

Design goals for responsible automation:
- Single-flight execution (`asyncio.Semaphore(1)`) prevents concurrent bursts.
- Polite minimum spacing between requests avoids hammering a consumer UI.
- Immediate fail-fast circuit breaker trips on HTTP 418 / 429 or UI limit banners
  and refuses further requests during cooldown (zero retries, zero evasion).
"""

from __future__ import annotations

import asyncio
import time
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from dataclasses import dataclass

TRIGGER_STATUS_CODES = frozenset({418, 429})


class CircuitOpenError(RuntimeError):
    """Raised immediately when the circuit breaker is open."""

    def __init__(self, reason: str, retry_after_s: float) -> None:
        self.reason = reason
        self.retry_after_s = max(0.0, retry_after_s)
        super().__init__(
            f"Circuit breaker is open ({reason}). "
            f"Cooling down for {self.retry_after_s:.1f}s to respect upstream limits."
        )


@dataclass(frozen=True)
class CircuitState:
    """Snapshot of the circuit breaker's current state (safe for /health)."""

    is_open: bool
    reason: str | None
    remaining_cooldown_s: float
    trip_count: int


class CircuitBreaker:
    """Fail-fast circuit breaker that halts requests on upstream rate-limit signals."""

    def __init__(
        self,
        cooldown_s: float = 300.0,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if cooldown_s <= 0:
            raise ValueError("cooldown_s must be positive.")
        self._cooldown_s = cooldown_s
        self._clock = clock
        self._open_until: float | None = None
        self._reason: str | None = None
        self._trip_count: int = 0

    def state(self) -> CircuitState:
        now = self._clock()
        if self._open_until is not None and now < self._open_until:
            return CircuitState(
                is_open=True,
                reason=self._reason,
                remaining_cooldown_s=round(self._open_until - now, 2),
                trip_count=self._trip_count,
            )
        if self._open_until is not None and now >= self._open_until:
            # Cooldown expired; transition back to closed.
            self._open_until = None
            self._reason = None
        return CircuitState(
            is_open=False,
            reason=None,
            remaining_cooldown_s=0.0,
            trip_count=self._trip_count,
        )

    def check(self) -> None:
        """Raise CircuitOpenError immediately if the breaker is open."""
        current = self.state()
        if current.is_open:
            raise CircuitOpenError(
                reason=current.reason or "rate_limit",
                retry_after_s=current.remaining_cooldown_s,
            )

    def trip(self, reason: str, cooldown_override_s: float | None = None) -> None:
        """Open the circuit breaker immediately."""
        duration = (
            self._cooldown_s if cooldown_override_s is None else max(0.1, cooldown_override_s)
        )
        self._open_until = self._clock() + duration
        self._reason = reason
        self._trip_count += 1

    def reset(self) -> None:
        """Manually close the circuit breaker (useful for tests or operator reset)."""
        self._open_until = None
        self._reason = None


class SingleFlightRateLimiter:
    """Serializes requests with asyncio.Semaphore(1) and enforces polite spacing."""

    def __init__(
        self,
        min_interval_s: float = 3.0,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
    ) -> None:
        if min_interval_s < 0:
            raise ValueError("min_interval_s must be non-negative.")
        self._min_interval_s = min_interval_s
        self._clock = clock
        self._sleep = sleep
        self._semaphore = asyncio.Semaphore(1)
        self._last_finished: float | None = None

    @property
    def min_interval_s(self) -> float:
        return self._min_interval_s

    @asynccontextmanager
    async def acquire(self) -> AsyncIterator[None]:
        """Acquire exclusive single-flight execution and wait for polite spacing."""
        async with self._semaphore:
            if self._last_finished is not None and self._min_interval_s > 0:
                elapsed = self._clock() - self._last_finished
                wait_s = self._min_interval_s - elapsed
                if wait_s > 0:
                    await self._sleep(wait_s)
            try:
                yield
            finally:
                self._last_finished = self._clock()
