"""Tests for src/crawlers/stack.py — httpx → Crawl4AI → Firecrawl 3-tier fallback."""

from __future__ import annotations

import asyncio
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from src.crawlers.politeness import PolitenessManager
from src.crawlers.stack import CrawlerStack, CrawlResult
from src.observability import EventBus


@pytest.fixture
def bus() -> EventBus:
    return EventBus()


@pytest.fixture
def politeness() -> PolitenessManager:
    return PolitenessManager(max_concurrency=5, per_domain_delay=0.0)


@pytest.fixture
def stack(bus: EventBus, politeness: PolitenessManager) -> CrawlerStack:
    return CrawlerStack(bus=bus, politeness=politeness, timeout=5)


# ---------------------------------------------------------------------------
# CrawlResult
# ---------------------------------------------------------------------------


class TestCrawlResult:
    def test_crawl_result_fields(self):
        r = CrawlResult(url="https://example.com", html="<h1>hello</h1>", tier="httpx")
        assert r.url == "https://example.com"
        assert r.html == "<h1>hello</h1>"
        assert r.tier == "httpx"

    def test_crawl_result_empty_html(self):
        r = CrawlResult(url="https://example.com", html="", tier="httpx")
        assert r.html == ""


# ---------------------------------------------------------------------------
# Tier 1: httpx succeeds
# ---------------------------------------------------------------------------


class TestHttpxTier:
    async def test_httpx_success(self, stack: CrawlerStack):
        """When httpx returns 200, no fallback needed."""
        with patch("httpx.AsyncClient") as MockClient:
            mock_resp = MagicMock()
            mock_resp.status_code = 200
            mock_resp.text = "<html>httpx result</html>"
            mock_resp.raise_for_status = MagicMock()

            mock_client = AsyncMock()
            mock_client.get = AsyncMock(return_value=mock_resp)
            mock_client.__aenter__ = AsyncMock(return_value=mock_client)
            mock_client.__aexit__ = AsyncMock(return_value=False)
            MockClient.return_value = mock_client

            result = await stack.fetch("https://example.com/page")

        assert result.html == "<html>httpx result</html>"
        assert result.tier == "httpx"

    async def test_httpx_success_no_crawl4ai_called(self, stack: CrawlerStack):
        """httpx success should NOT trigger Crawl4AI or Firecrawl."""
        with patch("httpx.AsyncClient") as MockClient, \
             patch.object(stack, "_fetch_crawl4ai", new_callable=AsyncMock) as mock_c4a, \
             patch.object(stack, "_fetch_firecrawl", new_callable=AsyncMock) as mock_fc:
            mock_resp = MagicMock()
            mock_resp.status_code = 200
            mock_resp.text = "<html>ok</html>"
            mock_resp.raise_for_status = MagicMock()

            mock_client = AsyncMock()
            mock_client.get = AsyncMock(return_value=mock_resp)
            mock_client.__aenter__ = AsyncMock(return_value=mock_client)
            mock_client.__aexit__ = AsyncMock(return_value=False)
            MockClient.return_value = mock_client

            await stack.fetch("https://example.com/page")

        mock_c4a.assert_not_called()
        mock_fc.assert_not_called()


# ---------------------------------------------------------------------------
# Tier 2: httpx fails → Crawl4AI succeeds
# ---------------------------------------------------------------------------


class TestCrawl4AIFallback:
    async def test_falls_back_to_crawl4ai(self, stack: CrawlerStack):
        """When httpx fails, Crawl4AI should be attempted."""
        with patch("httpx.AsyncClient") as MockClient, \
             patch.object(stack, "_fetch_crawl4ai", new_callable=AsyncMock) as mock_c4a:
            # httpx raises
            mock_client = AsyncMock()
            mock_client.get = AsyncMock(side_effect=Exception("httpx fail"))
            mock_client.__aenter__ = AsyncMock(return_value=mock_client)
            mock_client.__aexit__ = AsyncMock(return_value=False)
            MockClient.return_value = mock_client

            mock_c4a.return_value = "<html>crawl4ai result</html>"

            result = await stack.fetch("https://example.com/page")

        assert result.html == "<html>crawl4ai result</html>"
        assert result.tier == "crawl4ai"


# ---------------------------------------------------------------------------
# Tier 3: httpx + Crawl4AI fail → Firecrawl succeeds
# ---------------------------------------------------------------------------


class TestFirecrawlFallback:
    async def test_falls_back_to_firecrawl(self, stack: CrawlerStack):
        """When httpx and Crawl4AI both fail, Firecrawl should be attempted."""
        with patch("httpx.AsyncClient") as MockClient, \
             patch.object(stack, "_fetch_crawl4ai", new_callable=AsyncMock) as mock_c4a, \
             patch.object(stack, "_fetch_firecrawl", new_callable=AsyncMock) as mock_fc:
            # httpx raises
            mock_client = AsyncMock()
            mock_client.get = AsyncMock(side_effect=Exception("httpx fail"))
            mock_client.__aenter__ = AsyncMock(return_value=mock_client)
            mock_client.__aexit__ = AsyncMock(return_value=False)
            MockClient.return_value = mock_client

            # crawl4ai raises
            mock_c4a.side_effect = Exception("crawl4ai fail")

            # firecrawl succeeds
            mock_fc.return_value = "<html>firecrawl result</html>"

            result = await stack.fetch("https://example.com/page")

        assert result.html == "<html>firecrawl result</html>"
        assert result.tier == "firecrawl"


# ---------------------------------------------------------------------------
# All tiers fail → raises
# ---------------------------------------------------------------------------


class TestAllTiersFail:
    async def test_all_tiers_fail_raises(self, stack: CrawlerStack):
        """When all 3 tiers fail, CrawlerStack should raise."""
        with patch("httpx.AsyncClient") as MockClient, \
             patch.object(stack, "_fetch_crawl4ai", new_callable=AsyncMock) as mock_c4a, \
             patch.object(stack, "_fetch_firecrawl", new_callable=AsyncMock) as mock_fc:
            mock_client = AsyncMock()
            mock_client.get = AsyncMock(side_effect=Exception("httpx fail"))
            mock_client.__aenter__ = AsyncMock(return_value=mock_client)
            mock_client.__aexit__ = AsyncMock(return_value=False)
            MockClient.return_value = mock_client

            mock_c4a.side_effect = Exception("crawl4ai fail")
            mock_fc.side_effect = Exception("firecrawl fail")

            with pytest.raises(RuntimeError, match="All crawl tiers failed"):
                await stack.fetch("https://example.com/page")


# ---------------------------------------------------------------------------
# EventBus error emission
# ---------------------------------------------------------------------------


class TestErrorEmission:
    async def test_errors_emitted_to_eventbus(self, stack: CrawlerStack, bus: EventBus):
        """Each tier failure should emit an error event."""
        events: list = []
        sink = MagicMock()
        sink.emit = AsyncMock(side_effect=lambda e: events.append(e))
        bus.subscribe(sink)

        with patch("httpx.AsyncClient") as MockClient, \
             patch.object(stack, "_fetch_crawl4ai", new_callable=AsyncMock) as mock_c4a, \
             patch.object(stack, "_fetch_firecrawl", new_callable=AsyncMock) as mock_fc:
            mock_client = AsyncMock()
            mock_client.get = AsyncMock(side_effect=Exception("httpx fail"))
            mock_client.__aenter__ = AsyncMock(return_value=mock_client)
            mock_client.__aexit__ = AsyncMock(return_value=False)
            MockClient.return_value = mock_client

            mock_c4a.side_effect = Exception("crawl4ai fail")
            mock_fc.side_effect = Exception("firecrawl fail")

            with pytest.raises(RuntimeError):
                await stack.fetch("https://example.com/page")

        error_events = [e for e in events if e.type == "error"]
        assert len(error_events) >= 3  # one per tier


# ---------------------------------------------------------------------------
# render=False skips Crawl4AI and Firecrawl
# ---------------------------------------------------------------------------


class TestRenderFalse:
    async def test_render_false_skips_js_tiers(self, stack: CrawlerStack):
        """With render=False, only httpx should be attempted; no Crawl4AI/Firecrawl."""
        with patch("httpx.AsyncClient") as MockClient, \
             patch.object(stack, "_fetch_crawl4ai", new_callable=AsyncMock) as mock_c4a, \
             patch.object(stack, "_fetch_firecrawl", new_callable=AsyncMock) as mock_fc:
            mock_client = AsyncMock()
            mock_client.get = AsyncMock(side_effect=Exception("httpx fail"))
            mock_client.__aenter__ = AsyncMock(return_value=mock_client)
            mock_client.__aexit__ = AsyncMock(return_value=False)
            MockClient.return_value = mock_client

            with pytest.raises(RuntimeError, match="All crawl tiers failed"):
                await stack.fetch("https://example.com/page", render=False)

        mock_c4a.assert_not_called()
        mock_fc.assert_not_called()

    async def test_render_false_httpx_success(self, stack: CrawlerStack):
        """With render=False, httpx success returns normally."""
        with patch("httpx.AsyncClient") as MockClient:
            mock_resp = MagicMock()
            mock_resp.status_code = 200
            mock_resp.text = "<html>httpx only</html>"
            mock_resp.raise_for_status = MagicMock()

            mock_client = AsyncMock()
            mock_client.get = AsyncMock(return_value=mock_resp)
            mock_client.__aenter__ = AsyncMock(return_value=mock_client)
            mock_client.__aexit__ = AsyncMock(return_value=False)
            MockClient.return_value = mock_client

            result = await stack.fetch("https://example.com/page", render=False)

        assert result.tier == "httpx"


# ---------------------------------------------------------------------------
# Politeness integration
# ---------------------------------------------------------------------------


class TestPolitenessIntegration:
    async def test_politeness_acquire_called(self, bus: EventBus):
        """fetch() should go through PolitenessManager.acquire()."""
        politeness = PolitenessManager(max_concurrency=5, per_domain_delay=0.0)
        stack = CrawlerStack(bus=bus, politeness=politeness, timeout=5)

        acquired = False
        original_acquire = politeness.acquire

        from contextlib import asynccontextmanager

        @asynccontextmanager
        async def tracking_acquire(domain):
            nonlocal acquired
            async with original_acquire(domain):
                acquired = True
                yield

        with patch.object(politeness, "acquire", side_effect=tracking_acquire), \
             patch("httpx.AsyncClient") as MockClient:
            mock_resp = MagicMock()
            mock_resp.status_code = 200
            mock_resp.text = "<html>ok</html>"
            mock_resp.raise_for_status = MagicMock()

            mock_client = AsyncMock()
            mock_client.get = AsyncMock(return_value=mock_resp)
            mock_client.__aenter__ = AsyncMock(return_value=mock_client)
            mock_client.__aexit__ = AsyncMock(return_value=False)
            MockClient.return_value = mock_client

            await stack.fetch("https://example.com/page")

        assert acquired
