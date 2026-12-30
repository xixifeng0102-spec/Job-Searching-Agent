"""Tests for src/adapters/bigtech.py — 字节/阿里/腾讯 careers adapter."""

from __future__ import annotations

from pathlib import Path

import pytest

from src.adapters.base import SiteAdapter
from src.adapters.bigtech import BigTechAdapter
from src.config import Config, RuntimeConfig
from src.models import JobDetail, JobStub

FIXTURES_DIR = Path(__file__).parent / "fixtures" / "bigtech"


# ---------------------------------------------------------------------------
# Pytest fixtures
# ---------------------------------------------------------------------------


@pytest.fixture()
def config() -> Config:
    return Config(runtime=RuntimeConfig(fixtures_dir=FIXTURES_DIR))


@pytest.fixture()
def adapter(config: Config) -> BigTechAdapter:
    return BigTechAdapter(config=config)


# ---------------------------------------------------------------------------
# Protocol conformance
# ---------------------------------------------------------------------------


def test_protocol_conformance(adapter: BigTechAdapter):
    assert isinstance(adapter, SiteAdapter)


def test_site_name(adapter: BigTechAdapter):
    assert adapter.site_name == "bigtech"


# ---------------------------------------------------------------------------
# search() — aggregates all three companies
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_search_returns_stubs(adapter: BigTechAdapter):
    stubs = await adapter.search("AI算法")
    assert len(stubs) > 0
    assert all(isinstance(s, JobStub) for s in stubs)


@pytest.mark.asyncio
async def test_search_covers_three_companies(adapter: BigTechAdapter):
    stubs = await adapter.search("AI算法")
    companies = {s.company for s in stubs}
    assert "字节跳动" in companies
    assert "阿里巴巴" in companies
    assert "腾讯" in companies


@pytest.mark.asyncio
async def test_search_total_count(adapter: BigTechAdapter):
    """Each company has 5 results -> 15 total."""
    stubs = await adapter.search("AI算法")
    assert len(stubs) == 15


@pytest.mark.asyncio
async def test_search_stub_fields_bytedance(adapter: BigTechAdapter):
    stubs = await adapter.search("AI算法")
    bt_stubs = [s for s in stubs if s.company == "字节跳动"]
    first = bt_stubs[0]
    assert first.source == "bigtech"
    assert first.title == "AI算法工程师（校招）"
    assert first.location == "北京"
    assert first.salary == "30k-60k"
    assert "bt_70001" in first.url
    assert first.unique_hash == "bigtech:bt_70001"


@pytest.mark.asyncio
async def test_search_stub_fields_alibaba(adapter: BigTechAdapter):
    stubs = await adapter.search("AI算法")
    ali_stubs = [s for s in stubs if s.company == "阿里巴巴"]
    first = ali_stubs[0]
    assert first.title == "AI算法工程师-达摩院（校招）"
    assert first.location == "杭州"
    assert first.unique_hash == "bigtech:ali_80001"


@pytest.mark.asyncio
async def test_search_stub_fields_tencent(adapter: BigTechAdapter):
    stubs = await adapter.search("AI算法")
    tx_stubs = [s for s in stubs if s.company == "腾讯"]
    first = tx_stubs[0]
    assert first.title == "AI算法工程师（校招）"
    assert first.location == "深圳"
    assert first.unique_hash == "bigtech:tx_90001"


@pytest.mark.asyncio
async def test_search_deduplicates_urls(adapter: BigTechAdapter):
    stubs1 = await adapter.search("AI算法")
    stubs2 = await adapter.search("AI算法")
    assert len(stubs2) == 0


# ---------------------------------------------------------------------------
# fetch_detail() — parse JSON fixtures
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_fetch_detail_bytedance(adapter: BigTechAdapter):
    stub = JobStub(
        source="bigtech",
        title="AI算法工程师（校招）",
        company="字节跳动",
        url="https://jobs.bytedance.com/campus/position/bt_70001",
        unique_hash="bigtech:bt_70001",
        location="北京",
        salary="30k-60k",
    )
    detail = await adapter.fetch_detail(stub)
    assert isinstance(detail, JobDetail)
    assert detail.title == stub.title
    assert detail.source == "bigtech"
    assert "AI平台" in detail.description or "预训练" in detail.description
    assert detail.requirements is not None


@pytest.mark.asyncio
async def test_fetch_detail_alibaba(adapter: BigTechAdapter):
    stub = JobStub(
        source="bigtech",
        title="AI算法工程师-达摩院（校招）",
        company="阿里巴巴",
        url="https://talent.alibaba.com/position/ali_80001",
        unique_hash="bigtech:ali_80001",
        location="杭州",
        salary="35k-65k",
    )
    detail = await adapter.fetch_detail(stub)
    assert isinstance(detail, JobDetail)
    assert "达摩院" in detail.description or "AI核心" in detail.description
    assert len(detail.description) > 50


@pytest.mark.asyncio
async def test_fetch_detail_tencent(adapter: BigTechAdapter):
    stub = JobStub(
        source="bigtech",
        title="AI算法工程师（校招）",
        company="腾讯",
        url="https://careers.tencent.com/position/tx_90001",
        unique_hash="bigtech:tx_90001",
        location="深圳",
        salary="30k-60k",
    )
    detail = await adapter.fetch_detail(stub)
    assert isinstance(detail, JobDetail)
    assert "TEG" in detail.description or "AI算法" in detail.description
    assert detail.requirements is not None


@pytest.mark.asyncio
async def test_fetch_detail_records_success(adapter: BigTechAdapter):
    stub = JobStub(
        source="bigtech",
        title="AI算法工程师（校招）",
        company="字节跳动",
        url="https://jobs.bytedance.com/campus/position/bt_70001",
        unique_hash="bigtech:bt_70001",
    )
    await adapter.fetch_detail(stub)
    assert adapter._consecutive_failures == 0


# ---------------------------------------------------------------------------
# Fixture files existence (required by Task 22 spec)
# ---------------------------------------------------------------------------


def test_fixture_search_files_exist():
    for prefix in ("bytedance", "alibaba", "tencent"):
        path = FIXTURES_DIR / f"{prefix}_search_1.json"
        assert path.exists(), f"Missing: {path}"
        assert path.stat().st_size > 0


def test_fixture_detail_files_exist():
    detail_files = list(FIXTURES_DIR.glob("detail_*.json"))
    assert len(detail_files) >= 9, f"Expected ≥9 detail fixtures, got {len(detail_files)}"
    for f in detail_files:
        assert f.stat().st_size > 0


def test_fixture_directory_exists():
    assert FIXTURES_DIR.exists()
    assert FIXTURES_DIR.is_dir()


# ---------------------------------------------------------------------------
# Edge cases
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_search_empty_response(tmp_path: Path):
    """Empty search result from one company should not crash."""
    site_dir = tmp_path / "bigtech"
    site_dir.mkdir()
    empty_json = '{"code": 0, "data": {"job_list": []}}'
    (site_dir / "bytedance_search_1.json").write_text(empty_json)
    # Only bytedance fixture exists; alibaba/tencent will FileNotFoundError → skip
    cfg = Config(runtime=RuntimeConfig(fixtures_dir=site_dir))
    adp = BigTechAdapter(config=cfg)
    stubs = await adp.search("nonexistent")
    assert stubs == []


@pytest.mark.asyncio
async def test_company_resolution_by_url(adapter: BigTechAdapter):
    """_company_for_stub should correctly resolve by URL domain."""
    stub = JobStub(
        source="bigtech",
        title="Test",
        company="Unknown",
        url="https://careers.tencent.com/position/tx_90005",
        unique_hash="bigtech:tx_90005",
    )
    detail = await adapter.fetch_detail(stub)
    assert "混元" in detail.description or "大模型" in detail.description
