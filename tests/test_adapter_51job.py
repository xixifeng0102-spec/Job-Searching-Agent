"""Tests for src/adapters/fiveone_job.py — 51job adapter."""

from __future__ import annotations

from pathlib import Path

import pytest

from src.adapters.base import SiteAdapter
from src.adapters.fiveone_job import FiveOneJobAdapter
from src.config import Config, RuntimeConfig
from src.models import JobDetail, JobStub

FIXTURES_DIR = Path(__file__).parent / "fixtures" / "fiveone_job"


# ---------------------------------------------------------------------------
# Pytest fixtures
# ---------------------------------------------------------------------------


@pytest.fixture()
def config() -> Config:
    return Config(runtime=RuntimeConfig(fixtures_dir=FIXTURES_DIR))


@pytest.fixture()
def adapter(config: Config) -> FiveOneJobAdapter:
    return FiveOneJobAdapter(config=config)


# ---------------------------------------------------------------------------
# Protocol conformance
# ---------------------------------------------------------------------------


def test_protocol_conformance(adapter: FiveOneJobAdapter):
    assert isinstance(adapter, SiteAdapter)


def test_site_name(adapter: FiveOneJobAdapter):
    assert adapter.site_name == "fiveone_job"


# ---------------------------------------------------------------------------
# search() — parse JSON fixture into JobStubs
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_search_returns_stubs(adapter: FiveOneJobAdapter):
    stubs = await adapter.search("AI工程师")
    assert len(stubs) > 0
    assert all(isinstance(s, JobStub) for s in stubs)


@pytest.mark.asyncio
async def test_search_stub_fields(adapter: FiveOneJobAdapter):
    stubs = await adapter.search("AI工程师")
    first = stubs[0]
    assert first.source == "fiveone_job"
    assert first.title == "AI工程师"
    assert first.company == "字节跳动"
    assert first.location == "上海"
    assert first.salary == "15-25K"
    assert "100001" in first.url
    assert first.unique_hash  # non-empty


@pytest.mark.asyncio
async def test_search_deduplicates_urls(adapter: FiveOneJobAdapter):
    """Calling search twice with same keyword should not return duplicates."""
    stubs1 = await adapter.search("AI工程师")
    stubs2 = await adapter.search("AI工程师")
    # Second call should return 0 because all URLs were already seen
    assert len(stubs2) == 0


@pytest.mark.asyncio
async def test_search_multi_page(adapter: FiveOneJobAdapter):
    """search() should fetch multiple pages and return combined results."""
    stubs = await adapter.search("AI工程师")
    # 3 fixture pages: 5 + 3 + 2 = 10 jobs
    assert len(stubs) == 10


# ---------------------------------------------------------------------------
# fetch_detail() — parse HTML fixture into JobDetail
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_fetch_detail_returns_job_detail(adapter: FiveOneJobAdapter):
    stub = JobStub(
        source="fiveone_job",
        title="AI工程师",
        company="字节跳动",
        url="https://we.51job.com/web/job-detail?jobId=100001",
        unique_hash="fiveone_job:100001",
        location="上海",
        salary="15-25K",
    )
    detail = await adapter.fetch_detail(stub)
    assert isinstance(detail, JobDetail)
    assert detail.title == stub.title
    assert detail.company == stub.company
    assert "深度学习" in detail.description or "AI模型" in detail.description
    assert detail.source == "fiveone_job"


@pytest.mark.asyncio
async def test_fetch_detail_has_description(adapter: FiveOneJobAdapter):
    stub = JobStub(
        source="fiveone_job",
        title="机器学习工程师(校招)",
        company="百度在线",
        url="https://we.51job.com/web/job-detail?jobId=100002",
        unique_hash="fiveone_job:100002",
        location="北京",
        salary="20-35K",
    )
    detail = await adapter.fetch_detail(stub)
    assert len(detail.description) > 50
    assert "机器学习" in detail.description or "搜索" in detail.description


@pytest.mark.asyncio
async def test_fetch_detail_records_success(adapter: FiveOneJobAdapter):
    stub = JobStub(
        source="fiveone_job",
        title="AI工程师",
        company="字节跳动",
        url="https://we.51job.com/web/job-detail?jobId=100001",
        unique_hash="fiveone_job:100001",
    )
    await adapter.fetch_detail(stub)
    assert adapter._consecutive_failures == 0


# ---------------------------------------------------------------------------
# Fixture files existence (required by Task 9 spec)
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
    site_dir = tmp_path / "fiveone_job"
    site_dir.mkdir()
    empty_resp = '{"status":"1","msg":"成功","resultbody":{"job":{"items":[],"totalCount":"0"}}}'
    (site_dir / "search_page_1.json").write_text(empty_resp)
    cfg = Config(runtime=RuntimeConfig(fixtures_dir=site_dir))
    adp = FiveOneJobAdapter(config=cfg)
    stubs = await adp.search("nonexistent")
    assert stubs == []
