"""Tests for src/adapters/lagou.py — 拉勾招聘 adapter."""

from __future__ import annotations

from pathlib import Path

import pytest

from src.adapters.base import SiteAdapter
from src.adapters.lagou import LagouAdapter
from src.config import Config, RuntimeConfig
from src.models import JobDetail, JobStub

FIXTURES_DIR = Path(__file__).parent / "fixtures" / "lagou"


# ---------------------------------------------------------------------------
# Pytest fixtures
# ---------------------------------------------------------------------------


@pytest.fixture()
def config() -> Config:
    return Config(runtime=RuntimeConfig(fixtures_dir=FIXTURES_DIR))


@pytest.fixture()
def adapter(config: Config) -> LagouAdapter:
    return LagouAdapter(config=config)


# ---------------------------------------------------------------------------
# Protocol conformance
# ---------------------------------------------------------------------------


def test_protocol_conformance(adapter: LagouAdapter):
    assert isinstance(adapter, SiteAdapter)


def test_site_name(adapter: LagouAdapter):
    assert adapter.site_name == "lagou"


# ---------------------------------------------------------------------------
# search() — parse HTML fixture into JobStubs
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_search_returns_stubs(adapter: LagouAdapter):
    stubs = await adapter.search("AI算法")
    assert len(stubs) > 0
    assert all(isinstance(s, JobStub) for s in stubs)


@pytest.mark.asyncio
async def test_search_stub_fields(adapter: LagouAdapter):
    stubs = await adapter.search("AI算法")
    first = stubs[0]
    assert first.source == "lagou"
    assert first.title == "AI算法工程师（校招）"
    assert first.company == "百度"
    assert first.location == "北京"
    assert first.salary == "25k-50k"
    assert "lg_800001" in first.url
    assert first.unique_hash  # non-empty


@pytest.mark.asyncio
async def test_search_deduplicates_urls(adapter: LagouAdapter):
    """Calling search twice with same keyword should not return duplicates."""
    stubs1 = await adapter.search("AI算法")
    stubs2 = await adapter.search("AI算法")
    assert len(stubs2) == 0


@pytest.mark.asyncio
async def test_search_multi_page(adapter: LagouAdapter):
    """search() should fetch multiple pages and return combined results."""
    stubs = await adapter.search("AI算法")
    # 3 fixture pages: 5 + 3 + 2 = 10 jobs
    assert len(stubs) == 10


# ---------------------------------------------------------------------------
# fetch_detail() — parse HTML fixture into JobDetail
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_fetch_detail_returns_job_detail(adapter: LagouAdapter):
    stub = JobStub(
        source="lagou",
        title="AI算法工程师（校招）",
        company="百度",
        url="https://www.lagou.com/jobs/lg_800001.html",
        unique_hash="lagou:lg_800001",
        location="北京",
        salary="25k-50k",
    )
    detail = await adapter.fetch_detail(stub)
    assert isinstance(detail, JobDetail)
    assert detail.title == stub.title
    assert detail.company == stub.company
    assert "AI平台" in detail.description or "算法" in detail.description
    assert detail.source == "lagou"


@pytest.mark.asyncio
async def test_fetch_detail_has_description(adapter: LagouAdapter):
    stub = JobStub(
        source="lagou",
        title="NLP算法工程师",
        company="腾讯",
        url="https://www.lagou.com/jobs/lg_800003.html",
        unique_hash="lagou:lg_800003",
        location="深圳",
        salary="30k-60k",
    )
    detail = await adapter.fetch_detail(stub)
    assert len(detail.description) > 50
    assert "NLP" in detail.description or "大模型" in detail.description


@pytest.mark.asyncio
async def test_fetch_detail_records_success(adapter: LagouAdapter):
    stub = JobStub(
        source="lagou",
        title="AI算法工程师（校招）",
        company="百度",
        url="https://www.lagou.com/jobs/lg_800001.html",
        unique_hash="lagou:lg_800001",
    )
    await adapter.fetch_detail(stub)
    assert adapter._consecutive_failures == 0


# ---------------------------------------------------------------------------
# Fixture files existence (required by Task 21 spec)
# ---------------------------------------------------------------------------


def test_fixture_search_pages_exist():
    for i in range(1, 4):
        path = FIXTURES_DIR / f"search_page_{i}.html"
        assert path.exists(), f"Missing: {path}"
        assert path.stat().st_size > 0


def test_fixture_detail_pages_exist():
    detail_files = list(FIXTURES_DIR.glob("detail_*.html"))
    assert len(detail_files) >= 5, f"Expected ≥5 detail fixtures, got {len(detail_files)}"
    for f in detail_files:
        assert f.stat().st_size > 0


# ---------------------------------------------------------------------------
# Edge cases
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_search_empty_response(config: Config, tmp_path: Path):
    """Empty search result should return empty list, not crash."""
    site_dir = tmp_path / "lagou"
    site_dir.mkdir()
    empty_html = """<!DOCTYPE html><html><body>
    <div id="jobList"><ul class="item_con_list"></ul></div>
    </body></html>"""
    (site_dir / "search_page_1.html").write_text(empty_html)
    cfg = Config(runtime=RuntimeConfig(fixtures_dir=site_dir))
    adp = LagouAdapter(config=cfg)
    stubs = await adp.search("nonexistent")
    assert stubs == []


@pytest.mark.asyncio
async def test_extract_job_id():
    """_extract_job_id should extract ID from standard URL."""
    result = LagouAdapter._extract_job_id(
        "https://www.lagou.com/jobs/lg_800001.html"
    )
    assert result == "lg_800001"
