"""3-tier crawl stack: httpx → Crawl4AI → Firecrawl.

All exceptions are emitted as ``error`` events on the EventBus.
When ``render=False``, only the httpx tier is attempted (no JS rendering).
"""

from __future__ import annotations

import os
from dataclasses import dataclass

import httpx

from src.crawlers.politeness import PolitenessManager
from src.observability import EventBus


@dataclass
class CrawlResult:
    """Result returned by a successful crawl."""

    url: str
    html: str
    tier: str  # "httpx" | "crawl4ai" | "firecrawl"


class CrawlerStack:
    """httpx → Crawl4AI → Firecrawl fallback chain.

    Parameters
    ----------
    bus:
        EventBus to emit ``error`` events on tier failures.
    politeness:
        PolitenessManager for concurrency/domain-delay control.
    timeout:
        Request timeout in seconds (applies to httpx and Firecrawl).
    """

    def __init__(
        self,
        *,
        bus: EventBus,
        politeness: PolitenessManager,
        timeout: int = 30,
    ) -> None:
        self._bus = bus
        self._politeness = politeness
        self._timeout = timeout

    async def fetch(self, url: str, *, render: bool = True, run_id: str = "") -> CrawlResult:
        """Fetch *url* through the 3-tier stack.

        When *render* is ``False``, only the httpx (no-JS) tier is used.
        """
        domain = self._politeness.extract_domain(url)
        errors: list[str] = []

        # --- Tier 1: httpx (always attempted) ---
        try:
            html = await self._fetch_httpx(url, domain)
            return CrawlResult(url=url, html=html, tier="httpx")
        except Exception as exc:
            errors.append(f"httpx: {exc}")
            await self._bus.emit(
                "error",
                run_id=run_id,
                payload={"tier": "httpx", "url": url, "error": str(exc)},
            )

        if not render:
            raise RuntimeError(
                f"All crawl tiers failed for {url} (render=False, httpx only): {errors}"
            )

        # --- Tier 2: Crawl4AI (JS rendering) ---
        try:
            html = await self._fetch_crawl4ai(url)
            return CrawlResult(url=url, html=html, tier="crawl4ai")
        except Exception as exc:
            errors.append(f"crawl4ai: {exc}")
            await self._bus.emit(
                "error",
                run_id=run_id,
                payload={"tier": "crawl4ai", "url": url, "error": str(exc)},
            )

        # --- Tier 3: Firecrawl (cloud fallback) ---
        try:
            html = await self._fetch_firecrawl(url)
            return CrawlResult(url=url, html=html, tier="firecrawl")
        except Exception as exc:
            errors.append(f"firecrawl: {exc}")
            await self._bus.emit(
                "error",
                run_id=run_id,
                payload={"tier": "firecrawl", "url": url, "error": str(exc)},
            )

        raise RuntimeError(f"All crawl tiers failed for {url}: {errors}")

    # ------------------------------------------------------------------
    # Tier implementations
    # ------------------------------------------------------------------

    async def _fetch_httpx(self, url: str, domain: str) -> str:
        """Plain HTTP GET via httpx with politeness gating."""
        async with self._politeness.acquire(domain):
            ua = self._politeness.random_ua()
            async with httpx.AsyncClient(
                timeout=self._timeout,
                follow_redirects=True,
            ) as client:
                resp = await client.get(url, headers={"User-Agent": ua})
                resp.raise_for_status()
                return resp.text

    async def _fetch_crawl4ai(self, url: str) -> str:
        """JS-rendered fetch via Crawl4AI (Playwright-based)."""
        from crawl4ai import AsyncWebCrawler, CrawlerRunConfig

        config = CrawlerRunConfig(verbose=False)
        async with AsyncWebCrawler() as crawler:
            result = await crawler.arun(url=url, config=config)
            if not result.success:
                raise RuntimeError(f"Crawl4AI failed: {result.error_message}")
            return result.html

    async def _fetch_firecrawl(self, url: str) -> str:
        """Cloud-based scraping via Firecrawl API."""
        from firecrawl import FirecrawlApp

        api_key = os.environ.get("FIRECRAWL_API_KEY", "")
        if not api_key:
            raise RuntimeError("FIRECRAWL_API_KEY not set")

        app = FirecrawlApp(api_key=api_key)
        result = app.scrape_url(url, params={"formats": ["html"]})
        html = result.get("html", "")
        if not html:
            raise RuntimeError("Firecrawl returned empty HTML")
        return html
