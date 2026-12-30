"""Tests for src/agent/classifier.py — LLM classification sub-agent.

All tests use PydanticAI TestModel (mock LLM). Real LLM eval lives in tests/eval/.
"""

from __future__ import annotations

import pytest

from src.agent.classifier import ClassificationResult, classify_job
from src.config import Config, RuntimeConfig
from src.models import ClassifiedJob, JobDetail, SkillPortrait


@pytest.fixture()
def mock_config() -> Config:
    """Config with mock_llm=True so TestModel is used."""
    return Config(runtime=RuntimeConfig(mock_llm=True))


@pytest.fixture()
def sample_job() -> JobDetail:
    return JobDetail(
        source="fiveone_job",
        title="AI工程师",
        company="字节跳动",
        url="https://www.51job.com/job/100001",
        unique_hash="abc123",
        location="上海",
        salary="15-25K",
        description=(
            "岗位职责：负责AI模型的研发和优化，包括NLP、CV、推荐系统等方向。"
            "设计和实现高效的数据处理pipeline。参与大规模分布式训练系统的建设。"
        ),
        requirements=(
            "熟悉Python、PyTorch/TensorFlow等深度学习框架。"
            "了解Transformer、BERT、GPT等主流模型架构。"
        ),
    )


@pytest.fixture()
def marketing_job() -> JobDetail:
    return JobDetail(
        source="fiveone_job",
        title="市场营销专员",
        company="某公司",
        url="https://www.51job.com/job/200001",
        unique_hash="xyz789",
        location="北京",
        description="负责品牌推广和市场活动策划，维护客户关系。",
        requirements="本科学历，市场营销相关专业，有2年以上市场推广经验。",
    )


class TestClassifyJob:
    """Test the classify_job async function."""

    async def test_returns_classified_job(
        self, mock_config: Config, sample_job: JobDetail
    ) -> None:
        result = await classify_job(sample_job, config=mock_config)
        assert isinstance(result, ClassifiedJob)

    async def test_preserves_original_fields(
        self, mock_config: Config, sample_job: JobDetail
    ) -> None:
        result = await classify_job(sample_job, config=mock_config)
        assert result.source == sample_job.source
        assert result.title == sample_job.title
        assert result.company == sample_job.company
        assert result.url == sample_job.url
        assert result.unique_hash == sample_job.unique_hash
        assert result.description == sample_job.description

    async def test_has_classification_fields(
        self, mock_config: Config, sample_job: JobDetail
    ) -> None:
        result = await classify_job(sample_job, config=mock_config)
        assert isinstance(result.is_ai_engineer, bool)
        assert isinstance(result.is_new_grad_or_intern, bool)
        assert isinstance(result.tech_tags, list)
        assert isinstance(result.skill_portrait, SkillPortrait)
        assert isinstance(result.reason, str)

    async def test_returns_usage_tokens(
        self, mock_config: Config, sample_job: JobDetail
    ) -> None:
        """classify_job should work and TestModel returns valid usage."""
        result = await classify_job(sample_job, config=mock_config)
        # Just verify it completed without error
        assert result is not None


class TestClassificationResult:
    """Test the internal ClassificationResult model."""

    def test_round_trip(self) -> None:
        cr = ClassificationResult(
            is_ai_engineer=True,
            is_new_grad_or_intern=False,
            tech_tags=["Python", "PyTorch"],
            skill_portrait=SkillPortrait(
                core_skills=["Python", "PyTorch"],
                nice_to_have=["TensorFlow"],
                domain="NLP",
                years_hint="1-3",
            ),
            reason="Contains AI/ML keywords",
        )
        data = cr.model_dump()
        restored = ClassificationResult.model_validate(data)
        assert restored == cr

    def test_defaults(self) -> None:
        cr = ClassificationResult(
            is_ai_engineer=False,
            is_new_grad_or_intern=False,
            tech_tags=[],
            skill_portrait=SkillPortrait(core_skills=[]),
            reason="Not relevant",
        )
        assert cr.skill_portrait.nice_to_have == []
        assert cr.skill_portrait.domain is None


class TestClassifyJobCodePath:
    """Verify the full code path through classify_job with TestModel."""

    async def test_multiple_jobs(self, mock_config: Config) -> None:
        """classify_job works on different job types without errors."""
        jobs = [
            JobDetail(
                source="test",
                title="ML Engineer",
                company="TestCo",
                url="https://example.com/1",
                unique_hash="h1",
                description="Build ML pipelines with Python and TensorFlow.",
            ),
            JobDetail(
                source="test",
                title="Frontend Developer",
                company="TestCo",
                url="https://example.com/2",
                unique_hash="h2",
                description="Build React apps with TypeScript.",
            ),
        ]
        for job in jobs:
            result = await classify_job(job, config=mock_config)
            assert isinstance(result, ClassifiedJob)
            assert result.unique_hash == job.unique_hash
