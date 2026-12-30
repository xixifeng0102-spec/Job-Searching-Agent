"""Tests for src/adapters/nowcoder.py — 牛客网 adapter."""

from __future__ import annotations

from pathlib import Path

import pytest

from src.adapters.base import SiteAdapter
from src.adapters.nowcoder import NowcoderAdapter
from src.config import Config, RuntimeConfig
from src.models import JobDetail, JobStub

FIXTURES_DIR = Path(__file__).parent / "fixtures" / "nowcoder"


# ---------------------------------------------------------------------------
# Pytest fixtures
# ---------------------------------------------------------------------------


@pytest.fixture()
def config() -> Config:
    return Config(runtime=RuntimeConfig(fixtures_dir=FIXTURES_DIR))


@pytest.fixture()
def adapter(config: Config) -> NowcoderAdapter:
    return NowcoderAdapter(config=config)


# ---------------------------------------------------------------------------
# Protocol conformance
# ---------------------------------------------------------------------------


def test_protocol_conformance(adapter: NowcoderAdapter):
    assert isinstance(adapter, SiteAdapter)


def test_site_name(adapter: NowcoderAdapter):
    assert adapter.site_name == "nowcoder"


# ---------------------------------------------------------------------------
# search() — parse JSON fixture into JobStubs
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_search_returns_stubs(adapter: NowcoderAdapter):
    stubs = await adapter.search("AI算法")
    assert len(stubs) > 0
    assert all(isinstance(s, JobStub) for s in stubs)


@pytest.mark.asyncio
async def test_search_stub_fields(adapter: NowcoderAdapter):
    stubs = await adapter.search("AI算法")
    first = stubs[0]
    assert first.source == "nowcoder"
    assert first.title == "AI算法工程师（校招）"
    assert first.company == "字节跳动"
    assert first.location == "北京"
    assert first.salary == "25k-45k·15薪"
    assert "nc_300001" in first.url
    assert first.unique_hash  # non-empty


@pytest.mark.asyncio
async def test_search_deduplicates_urls(adapter: NowcoderAdapter):
    """Calling search twice with same keyword should not return duplicates."""
    stubs1 = await adapter.search("AI算法")
    stubs2 = await adapter.search("AI算法")
    assert len(stubs2) == 0


@pytest.mark.asyncio
async def test_search_multi_page(adapter: NowcoderAdapter):
    """search() should fetch multiple pages and return combined results."""
    stubs = await adapter.search("AI算法")
    # 3 fixture pages: 5 + 3 + 2 = 10 jobs
    assert len(stubs) == 10


# ---------------------------------------------------------------------------
# fetch_detail() — parse HTML fixture into JobDetail
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_fetch_detail_returns_job_detail(adapter: NowcoderAdapter):
    stub = JobStub(
        source="nowcoder",
        title="AI算法工程师（校招）",
        company="字节跳动",
        url="https://www.nowcoder.com/jobs/detail/nc_300001",
        unique_hash="nowcoder:nc_300001",
        location="北京",
        salary="25k-45k·15薪",
    )
    detail = await adapter.fetch_detail(stub)
    assert isinstance(detail, JobDetail)
    assert detail.title == stub.title
    assert detail.company == stub.company
    assert "AI平台" in detail.description or "算法" in detail.description
    assert detail.source == "nowcoder"


@pytest.mark.asyncio
async def test_fetch_detail_has_description(adapter: NowcoderAdapter):
    stub = JobStub(
        source="nowcoder",
        title="NLP算法实习生",
        company="腾讯",
        url="https://www.nowcoder.com/jobs/detail/nc_300003",
        unique_hash="nowcoder:nc_300003",
        location="深圳",
        salary="250-400/天",
    )
    detail = await adapter.fetch_detail(stub)
    assert len(detail.description) > 50
    assert "NLP" in detail.description or "大模型" in detail.description


@pytest.mark.asyncio
async def test_fetch_detail_records_success(adapter: NowcoderAdapter):
    stub = JobStub(
        source="nowcoder",
        title="AI算法工程师（校招）",
        company="字节跳动",
        url="https://www.nowcoder.com/jobs/detail/nc_300001",
        unique_hash="nowcoder:nc_300001",
    )
    await adapter.fetch_detail(stub)
    assert adapter._consecutive_failures == 0


# ---------------------------------------------------------------------------
# Fixture files existence (required by Task 20 spec)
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
    site_dir = tmp_path / "nowcoder"
    site_dir.mkdir()
    empty_resp = '{"code":0,"msg":"success","data":{"total":0,"records":[]}}'
    (site_dir / "search_page_1.json").write_text(empty_resp)
    cfg = Config(runtime=RuntimeConfig(fixtures_dir=site_dir))
    adp = NowcoderAdapter(config=cfg)
    stubs = await adp.search("nonexistent")
    assert stubs == []


@pytest.mark.asyncio
async def test_extract_job_id():
    """_extract_job_id should extract ID from standard URL."""
    result = NowcoderAdapter._extract_job_id(
        "https://www.nowcoder.com/jobs/detail/nc_300001"
    )
    assert result == "nc_300001"
