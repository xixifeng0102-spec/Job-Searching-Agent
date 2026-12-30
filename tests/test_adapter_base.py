"""Tests for src/adapters/base.py — SiteAdapter Protocol + BaseAdapter."""

from __future__ import annotations

import asyncio
from pathlib import Path
from unittest.mock import AsyncMock, patch

import pytest

from src.adapters.base import BaseAdapter, SiteAdapter
from src.config import Config, RuntimeConfig
from src.crawlers.stack import CrawlResult


# ---------------------------------------------------------------------------
# Fixtures (pytest)
# ---------------------------------------------------------------------------


@pytest.fixture()
def config() -> Config:
    return Config()


@pytest.fixture()
def fixtures_config(tmp_path: Path) -> Config:
    """Config with runtime.fixtures_dir pointing to a temp dir."""
    site_dir = tmp_path / "test_site"
    site_dir.mkdir()
    (site_dir / "page.html").write_text("<html>fixture</html>")
    (site_dir / "data.json").write_text('{"ok": true}')
    return Config(runtime=RuntimeConfig(fixtures_dir=site_dir))


@pytest.fixture()
def adapter(config: Config) -> BaseAdapter:
    return BaseAdapter(config=config, site_name="test_site")


@pytest.fixture()
def fixture_adapter(fixtures_config: Config) -> BaseAdapter:
    return BaseAdapter(config=fixtures_config, site_name="test_site")


# ---------------------------------------------------------------------------
# Protocol conformance
# ---------------------------------------------------------------------------


class _DummyAdapter(BaseAdapter):
    """Minimal concrete adapter for protocol check."""

    async def search(self, keyword: str) -> list:
        return []

    async def fetch_detail(self, stub):  # type: ignore[override]
        return stub  # type: ignore[return-value]


def test_protocol_conformance():
    cfg = Config()
    dummy = _DummyAdapter(config=cfg, site_name="dummy")
    assert isinstance(dummy, SiteAdapter)


# ---------------------------------------------------------------------------
# URL dedup
# ---------------------------------------------------------------------------


def test_url_dedup(adapter: BaseAdapter):
    assert not adapter.is_seen("https://example.com/1")
    adapter.mark_seen("https://example.com/1")
    assert adapter.is_seen("https://example.com/1")
    assert not adapter.is_seen("https://example.com/2")


# ---------------------------------------------------------------------------
# Circuit breaker
# ---------------------------------------------------------------------------


def test_circuit_breaker_trips_after_threshold(adapter: BaseAdapter):
    assert not adapter.tripped
    for _ in range(4):
        adapter.record_failure()
        assert not adapter.tripped
    adapter.record_failure()  # 5th failure
    assert adapter.tripped


def test_circuit_breaker_resets_on_success(adapter: BaseAdapter):
    for _ in range(4):
        adapter.record_failure()
    adapter.record_success()
    assert not adapter.tripped
    # Need another 5 consecutive failures to trip
    for _ in range(5):
        adapter.record_failure()
    assert adapter.tripped


# ---------------------------------------------------------------------------
# Fixtures mode — fetch() reads files, NOT network
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_fetch_fixtures_html(fixture_adapter: BaseAdapter):
    result = await fixture_adapter.fetch("https://ignored.com", filename="page.html")
    assert result == "<html>fixture</html>"


@pytest.mark.asyncio
async def test_fetch_fixtures_json(fixture_adapter: BaseAdapter):
    result = await fixture_adapter.fetch("https://ignored.com", filename="data.json")
    assert result == '{"ok": true}'


@pytest.mark.asyncio
async def test_fetch_fixtures_missing_file(fixture_adapter: BaseAdapter):
    with pytest.raises(FileNotFoundError, match="Fixture file not found"):
        await fixture_adapter.fetch("https://ignored.com", filename="nonexistent.html")


@pytest.mark.asyncio
async def test_fetch_fixtures_does_not_use_crawler(fixtures_config: Config):
    """Fixtures mode must never touch the CrawlerStack."""
    mock_crawler = AsyncMock()
    adapter = BaseAdapter(
        config=fixtures_config,
        crawler=mock_crawler,
        site_name="test_site",
    )
    await adapter.fetch("https://ignored.com", filename="page.html")
    mock_crawler.fetch.assert_not_called()


# ---------------------------------------------------------------------------
# Live mode — delegates to CrawlerStack
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_fetch_live_delegates_to_crawler(config: Config):
    mock_crawler = AsyncMock()
    mock_crawler.fetch.return_value = CrawlResult(
        url="https://example.com", html="<html>live</html>", tier="httpx"
    )
    adapter = BaseAdapter(
        config=config,
        crawler=mock_crawler,
        site_name="test_site",
    )
    result = await adapter.fetch(
        "https://example.com", filename="ignored.html", render=False, run_id="run-1"
    )
    assert result == "<html>live</html>"
    mock_crawler.fetch.assert_awaited_once_with(
        "https://example.com", render=False, run_id="run-1"
    )


@pytest.mark.asyncio
async def test_fetch_live_no_crawler_raises(adapter: BaseAdapter):
    """Live mode without a CrawlerStack should raise RuntimeError."""
    with pytest.raises(RuntimeError, match="CrawlerStack not provided"):
        await adapter.fetch("https://example.com", filename="page.html")


# ---------------------------------------------------------------------------
# site_name attribute
# ---------------------------------------------------------------------------


def test_site_name(adapter: BaseAdapter):
    assert adapter.site_name == "test_site"
