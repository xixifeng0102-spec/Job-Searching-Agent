"""Tests for src/crawlers/politeness.py — semaphore + per-domain delay + UA pool."""

from __future__ import annotations

import asyncio
import time
from unittest.mock import AsyncMock

import pytest

from src.crawlers.politeness import DomainThrottle, PolitenessManager, UA_POOL


# ---------------------------------------------------------------------------
# UA pool
# ---------------------------------------------------------------------------


class TestUAPool:
    def test_ua_pool_is_nonempty(self):
        assert len(UA_POOL) >= 3

    def test_ua_pool_entries_are_strings(self):
        for ua in UA_POOL:
            assert isinstance(ua, str)
            assert len(ua) > 10

    def test_random_ua_returns_from_pool(self):
        mgr = PolitenessManager(max_concurrency=5, per_domain_delay=0.0)
        for _ in range(20):
            assert mgr.random_ua() in UA_POOL


# ---------------------------------------------------------------------------
# Global semaphore
# ---------------------------------------------------------------------------


class TestSemaphore:
    async def test_concurrency_limited(self):
        mgr = PolitenessManager(max_concurrency=2, per_domain_delay=0.0)
        active = 0
        max_active = 0

        async def worker(domain: str):
            nonlocal active, max_active
            async with mgr.acquire(domain):
                active += 1
                max_active = max(max_active, active)
                await asyncio.sleep(0.05)
                active -= 1

        await asyncio.gather(*(worker("example.com") for _ in range(6)))
        assert max_active <= 2


# ---------------------------------------------------------------------------
# Per-domain delay
# ---------------------------------------------------------------------------


class TestPerDomainDelay:
    async def test_per_domain_delay_enforced(self):
        delay = 0.15
        mgr = PolitenessManager(max_concurrency=10, per_domain_delay=delay)

        times: list[float] = []

        async def worker():
            async with mgr.acquire("slow.example.com"):
                times.append(time.monotonic())

        # Run 3 requests sequentially via the domain lock
        for _ in range(3):
            await worker()

        # Each subsequent request should be >= delay apart
        for i in range(1, len(times)):
            assert times[i] - times[i - 1] >= delay * 0.9  # allow small float tolerance

    async def test_different_domains_independent(self):
        mgr = PolitenessManager(max_concurrency=10, per_domain_delay=0.2)

        t_start = time.monotonic()

        async def worker(domain: str):
            async with mgr.acquire(domain):
                pass

        # Two different domains should not wait for each other
        await asyncio.gather(worker("a.com"), worker("b.com"))
        elapsed = time.monotonic() - t_start
        assert elapsed < 0.15  # should be near-instant


# ---------------------------------------------------------------------------
# DomainThrottle
# ---------------------------------------------------------------------------


class TestDomainThrottle:
    async def test_throttle_delays_second_call(self):
        throttle = DomainThrottle(delay=0.1)
        t0 = time.monotonic()
        await throttle.wait()
        await throttle.wait()
        elapsed = time.monotonic() - t0
        assert elapsed >= 0.09  # at least one delay

    async def test_throttle_no_delay_on_first_call(self):
        throttle = DomainThrottle(delay=0.5)
        t0 = time.monotonic()
        await throttle.wait()
        elapsed = time.monotonic() - t0
        assert elapsed < 0.1


# ---------------------------------------------------------------------------
# URL → domain extraction
# ---------------------------------------------------------------------------


class TestDomainExtraction:
    def test_extract_domain_from_url(self):
        mgr = PolitenessManager(max_concurrency=5, per_domain_delay=0.0)
        assert mgr.extract_domain("https://www.51job.com/jobs/123") == "www.51job.com"
        assert mgr.extract_domain("http://example.com:8080/path") == "example.com"
        assert mgr.extract_domain("https://api.lagou.com/v2/search") == "api.lagou.com"
