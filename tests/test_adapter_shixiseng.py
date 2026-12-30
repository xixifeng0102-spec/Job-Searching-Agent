"""Tests for src/adapters/shixiseng.py — 实习僧 adapter."""

from __future__ import annotations

from pathlib import Path

import pytest

from src.adapters.base import SiteAdapter
from src.adapters.shixiseng import ShixisengAdapter
from src.config import Config, RuntimeConfig
from src.models import JobDetail, JobStub

FIXTURES_DIR = Path(__file__).parent / "fixtures" / "shixiseng"


# ---------------------------------------------------------------------------
# Pytest fixtures
# ---------------------------------------------------------------------------


@pytest.fixture()
def config() -> Config:
    return Config(runtime=RuntimeConfig(fixtures_dir=FIXTURES_DIR))


@pytest.fixture()
def adapter(config: Config) -> ShixisengAdapter:
    return ShixisengAdapter(config=config)


# ---------------------------------------------------------------------------
# Protocol conformance
# ---------------------------------------------------------------------------


def test_protocol_conformance(adapter: ShixisengAdapter):
    assert isinstance(adapter, SiteAdapter)


def test_site_name(adapter: ShixisengAdapter):
    assert adapter.site_name == "shixiseng"


# ---------------------------------------------------------------------------
# search() — parse JSON fixture into JobStubs
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_search_returns_stubs(adapter: ShixisengAdapter):
    stubs = await adapter.search("AI实习")
    assert len(stubs) > 0
    assert all(isinstance(s, JobStub) for s in stubs)


@pytest.mark.asyncio
async def test_search_stub_fields(adapter: ShixisengAdapter):
    stubs = await adapter.search("AI实习")
    first = stubs[0]
    assert first.source == "shixiseng"
    assert first.title == "AI算法实习生"
    assert first.company == "美团"
    assert first.location == "北京"
    assert first.salary == "200-300/天"
    assert "sxs_200001" in first.url
    assert first.unique_hash  # non-empty


@pytest.mark.asyncio
async def test_search_deduplicates_urls(adapter: ShixisengAdapter):
    """Calling search twice with same keyword should not return duplicates."""
    stubs1 = await adapter.search("AI实习")
    stubs2 = await adapter.search("AI实习")
    assert len(stubs2) == 0


@pytest.mark.asyncio
async def test_search_multi_page(adapter: ShixisengAdapter):
    """search() should fetch multiple pages and return combined results."""
    stubs = await adapter.search("AI实习")
    # 3 fixture pages: 5 + 3 + 2 = 10 jobs
    assert len(stubs) == 10


# ---------------------------------------------------------------------------
# fetch_detail() — parse HTML fixture into JobDetail
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_fetch_detail_returns_job_detail(adapter: ShixisengAdapter):
    stub = JobStub(
        source="shixiseng",
        title="AI算法实习生",
        company="美团",
        url="https://www.shixiseng.com/intern/sxs_200001",
        unique_hash="shixiseng:sxs_200001",
        location="北京",
        salary="200-300/天",
    )
    detail = await adapter.fetch_detail(stub)
    assert isinstance(detail, JobDetail)
    assert detail.title == stub.title
    assert detail.company == stub.company
    assert "AI平台" in detail.description or "算法" in detail.description
    assert detail.source == "shixiseng"


@pytest.mark.asyncio
async def test_fetch_detail_has_description(adapter: ShixisengAdapter):
    stub = JobStub(
        source="shixiseng",
        title="NLP实习生",
        company="华为技术",
        url="https://www.shixiseng.com/intern/sxs_200003",
        unique_hash="shixiseng:sxs_200003",
        location="深圳",
        salary="300-500/天",
    )
    detail = await adapter.fetch_detail(stub)
    assert len(detail.description) > 50
    assert "NLP" in detail.description or "大模型" in detail.description


@pytest.mark.asyncio
async def test_fetch_detail_records_success(adapter: ShixisengAdapter):
    stub = JobStub(
        source="shixiseng",
        title="AI算法实习生",
        company="美团",
        url="https://www.shixiseng.com/intern/sxs_200001",
        unique_hash="shixiseng:sxs_200001",
    )
    await adapter.fetch_detail(stub)
    assert adapter._consecutive_failures == 0


# ---------------------------------------------------------------------------
# Fixture files existence (required by Task 19 spec)
# ---------------------------------------------------------------------------


def test_fixture_search_pages_exist():
    for i in range(1, 4):
        path = FIXTURES_DIR / f"search_page_{i}.json"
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
    site_dir = tmp_path / "shixiseng"
    site_dir.mkdir()
    empty_resp = '{"code":0,"msg":"success","data":{"total":0,"list":[]}}'
    (site_dir / "search_page_1.json").write_text(empty_resp)
    cfg = Config(runtime=RuntimeConfig(fixtures_dir=site_dir))
    adp = ShixisengAdapter(config=cfg)
    stubs = await adp.search("nonexistent")
    assert stubs == []


@pytest.mark.asyncio
async def test_extract_intern_id():
    """_extract_intern_id should extract ID from standard URL."""
    result = ShixisengAdapter._extract_intern_id(
        "https://www.shixiseng.com/intern/sxs_200001"
    )
    assert result == "sxs_200001"
