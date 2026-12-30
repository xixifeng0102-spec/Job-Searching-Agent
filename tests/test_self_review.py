"""Tests for src/agent/self_review.py — final quality audit sub-agent.

All tests use PydanticAI TestModel (mock LLM). Real LLM eval lives in tests/eval/.
"""

from __future__ import annotations

import pytest

from src.agent.self_review import ReviewResult, self_review
from src.config import Config, RuntimeConfig
from src.models import ClassifiedJob, SkillPortrait


@pytest.fixture()
def mock_config() -> Config:
    """Config with mock_llm=True so TestModel is used."""
    return Config(runtime=RuntimeConfig(mock_llm=True))


def _make_job(
    unique_hash: str,
    title: str = "AI Engineer",
    company: str = "TestCo",
    is_ai: bool = True,
) -> ClassifiedJob:
    """Helper to create a ClassifiedJob for testing."""
    return ClassifiedJob(
        source="test",
        title=title,
        company=company,
        url=f"https://example.com/{unique_hash}",
        unique_hash=unique_hash,
        description="Build ML pipelines.",
        is_ai_engineer=is_ai,
        is_new_grad_or_intern=True,
        tech_tags=["Python", "PyTorch"],
        skill_portrait=SkillPortrait(core_skills=["Python"]),
        reason="Test classification",
    )


class TestSelfReview:
    """Test the self_review async function."""

    async def test_returns_list_of_strings(self, mock_config: Config) -> None:
        jobs = [_make_job("h1"), _make_job("h2"), _make_job("h3")]
        result = await self_review(jobs, config=mock_config)
        assert isinstance(result, list)
        assert all(isinstance(jid, str) for jid in result)

    async def test_returns_subset_of_input_hashes(self, mock_config: Config) -> None:
        jobs = [_make_job("h1"), _make_job("h2"), _make_job("h3")]
        input_hashes = {j.unique_hash for j in jobs}
        result = await self_review(jobs, config=mock_config)
        assert set(result).issubset(input_hashes)

    async def test_empty_input_returns_empty(self, mock_config: Config) -> None:
        result = await self_review([], config=mock_config)
        assert result == []

    async def test_single_job(self, mock_config: Config) -> None:
        jobs = [_make_job("only")]
        result = await self_review(jobs, config=mock_config)
        assert isinstance(result, list)
        assert set(result).issubset({"only"})

    async def test_handles_varied_jobs(self, mock_config: Config) -> None:
        """self_review works on a mix of job types without error."""
        jobs = [
            _make_job("a1", title="ML Engineer", is_ai=True),
            _make_job("a2", title="Frontend Dev", is_ai=False),
            _make_job("a3", title="NLP Researcher", is_ai=True),
            _make_job("a4", title="Marketing Intern", is_ai=False),
            _make_job("a5", title="Data Scientist", is_ai=True),
        ]
        result = await self_review(jobs, config=mock_config)
        assert isinstance(result, list)
        input_hashes = {j.unique_hash for j in jobs}
        assert set(result).issubset(input_hashes)


class TestReviewResult:
    """Test the internal ReviewResult model."""

    def test_round_trip(self) -> None:
        rr = ReviewResult(
            remove_ids=["h1", "h3"],
            reasons={"h1": "Duplicate posting", "h3": "Not AI-related"},
        )
        data = rr.model_dump()
        restored = ReviewResult.model_validate(data)
        assert restored == rr

    def test_defaults(self) -> None:
        rr = ReviewResult(remove_ids=[], reasons={})
        assert rr.remove_ids == []
        assert rr.reasons == {}

    def test_remove_ids_must_be_strings(self) -> None:
        rr = ReviewResult(remove_ids=["x", "y"], reasons={})
        assert all(isinstance(x, str) for x in rr.remove_ids)
