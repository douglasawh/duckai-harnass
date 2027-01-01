"""Tests for SingleFlightRateLimiter, CircuitBreaker, and Retry-After parsing."""

from __future__ import annotations

import asyncio
from datetime import UTC, datetime, timedelta
from email.utils import format_datetime

import pytest

from duckai_harness.rate_limiter import (
    CircuitBreaker,
    CircuitOpenError,
    SingleFlightRateLimiter,
    parse_retry_after,
)


class FakeClock:
    def __init__(self, start: float = 0.0) -> None:
        self.now = start

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


def test_parse_retry_after_handles_seconds_dates_and_invalid() -> None:
    assert parse_retry_after("42", default_s=300.0) == pytest.approx(42.0)
    assert parse_retry_after("0", default_s=300.0) == 0.0
    assert parse_retry_after("-5", default_s=300.0) == 0.0
    assert parse_retry_after("", default_s=120.0) == 120.0
    assert parse_retry_after(None, default_s=120.0) == 120.0
    assert parse_retry_after("not-a-date", default_s=90.0) == 90.0

    future = datetime.now(UTC) + timedelta(seconds=60)
    parsed = parse_retry_after(format_datetime(future, usegmt=True), default_s=300.0)
    assert 40.0 <= parsed <= 65.0


def test_circuit_breaker_trips_and_recovers_after_cooldown() -> None:
    clock = FakeClock()
    breaker = CircuitBreaker(cooldown_s=60.0, clock=clock)

    assert not breaker.state().is_open
    breaker.check()  # Should not raise.

    breaker.trip("http_429")
    state = breaker.state()
    assert state.is_open
    assert state.reason == "http_429"
    assert state.trip_count == 1
    assert state.remaining_cooldown_s == 60.0

    with pytest.raises(CircuitOpenError):
        breaker.check()

    clock.advance(59.0)
    assert breaker.state().is_open

    clock.advance(2.0)
    assert not breaker.state().is_open
    breaker.check()


def test_circuit_breaker_manual_reset() -> None:
    breaker = CircuitBreaker(cooldown_s=300.0)
    breaker.trip("http_418")
    assert breaker.state().is_open
    breaker.reset()
    assert not breaker.state().is_open


def test_single_flight_rate_limiter_enforces_spacing_with_jitter() -> None:
    clock = FakeClock()
    sleeps: list[float] = []

    async def fake_sleep(duration: float) -> None:
        sleeps.append(duration)
        clock.advance(duration)

    limiter = SingleFlightRateLimiter(
        min_interval_s=3.0,
        jitter_s=1.0,
        clock=clock,
        sleep=fake_sleep,
        jitter_fn=lambda max_j: max_j * 0.5,
    )

    async def run() -> None:
        async with limiter.acquire():
            assert limiter.is_busy
            clock.advance(0.5)
        assert not limiter.is_busy
        async with limiter.acquire():
            clock.advance(0.5)

    asyncio.run(run())
    assert sleeps == pytest.approx([3.5])


def test_single_flight_rate_limiter_releases_lock_on_exception_and_cancel() -> None:
    limiter = SingleFlightRateLimiter(min_interval_s=0.0)

    async def fail() -> None:
        async with limiter.acquire():
            raise RuntimeError("boom")

    async def cancel_target() -> None:
        async with limiter.acquire():
            await asyncio.sleep(10.0)

    async def run() -> None:
        with pytest.raises(RuntimeError, match="boom"):
            await fail()
        assert not limiter.is_busy

        task = asyncio.create_task(cancel_target())
        await asyncio.sleep(0.01)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert not limiter.is_busy

        # Lock must be immediately acquirable afterwards.
        async with limiter.acquire():
            assert limiter.is_busy

    asyncio.run(run())


def test_single_flight_rate_limiter_serializes_concurrent_calls() -> None:
    limiter = SingleFlightRateLimiter(min_interval_s=0.0)
    active = 0
    max_active = 0

    async def worker() -> None:
        nonlocal active, max_active
        async with limiter.acquire():
            active += 1
            max_active = max(max_active, active)
            await asyncio.sleep(0.02)
            active -= 1

    async def run() -> None:
        await asyncio.gather(worker(), worker(), worker())

    asyncio.run(run())
    assert max_active == 1
