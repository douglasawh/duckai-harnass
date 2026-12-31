"""Tests for SingleFlightRateLimiter and CircuitBreaker."""

from __future__ import annotations

import asyncio

import pytest

from duckai_harness.rate_limiter import (
    CircuitBreaker,
    CircuitOpenError,
    SingleFlightRateLimiter,
)


class FakeClock:
    def __init__(self, start: float = 0.0) -> None:
        self.now = start

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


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


def test_single_flight_rate_limiter_enforces_spacing() -> None:
    clock = FakeClock()
    sleeps: list[float] = []

    async def fake_sleep(duration: float) -> None:
        sleeps.append(duration)
        clock.advance(duration)

    limiter = SingleFlightRateLimiter(min_interval_s=3.0, clock=clock, sleep=fake_sleep)

    async def run() -> None:
        async with limiter.acquire():
            clock.advance(0.5)
        async with limiter.acquire():
            clock.advance(0.5)

    asyncio.run(run())
    assert sleeps == pytest.approx([3.0])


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
