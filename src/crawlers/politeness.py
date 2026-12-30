"""Politeness layer — global semaphore + per-domain delay + UA pool.

Usage::

    mgr = PolitenessManager(max_concurrency=5, per_domain_delay=1.0)

    async with mgr.acquire("www.51job.com"):
        resp = await client.get(url, headers={"User-Agent": mgr.random_ua()})
"""

from __future__ import annotations

import asyncio
import random
import time
from contextlib import asynccontextmanager
from typing import AsyncIterator
from urllib.parse import urlparse


# ---------------------------------------------------------------------------
# User-Agent pool
# ---------------------------------------------------------------------------

UA_POOL: list[str] = [
    # Chrome on Windows
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36",
    # Chrome on Mac
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36",
    # Firefox on Windows
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64; rv:125.0) Gecko/20100101 Firefox/125.0",
    # Safari on Mac
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/605.1.15 (KHTML, like Gecko) Version/17.4 Safari/605.1.15",
    # Edge on Windows
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36 Edg/124.0.0.0",
]


# ---------------------------------------------------------------------------
# DomainThrottle — per-domain delay tracker
# ---------------------------------------------------------------------------


class DomainThrottle:
    """Enforces a minimum delay between consecutive requests to the same domain."""

    def __init__(self, delay: float) -> None:
        self._delay = delay
        self._last: float = 0.0
        self._lock = asyncio.Lock()

    async def wait(self) -> None:
        async with self._lock:
            now = time.monotonic()
            wait_time = self._delay - (now - self._last)
            if wait_time > 0 and self._last > 0:
                await asyncio.sleep(wait_time)
            self._last = time.monotonic()


# ---------------------------------------------------------------------------
# PolitenessManager
# ---------------------------------------------------------------------------


class PolitenessManager:
    """Global concurrency limiter + per-domain delay + UA rotation."""

    def __init__(self, max_concurrency: int = 5, per_domain_delay: float = 1.0) -> None:
        self._semaphore = asyncio.Semaphore(max_concurrency)
        self._per_domain_delay = per_domain_delay
        self._throttles: dict[str, DomainThrottle] = {}

    def _get_throttle(self, domain: str) -> DomainThrottle:
        if domain not in self._throttles:
            self._throttles[domain] = DomainThrottle(self._per_domain_delay)
        return self._throttles[domain]

    @staticmethod
    def extract_domain(url: str) -> str:
        """Extract the hostname from a URL."""
        return urlparse(url).hostname or url

    def random_ua(self) -> str:
        """Return a random User-Agent string from the pool."""
        return random.choice(UA_POOL)

    @asynccontextmanager
    async def acquire(self, domain: str) -> AsyncIterator[None]:
        """Acquire global semaphore + respect per-domain delay."""
        throttle = self._get_throttle(domain)
        await throttle.wait()
        async with self._semaphore:
            yield
