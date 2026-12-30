"""Real-LLM evaluation for the self-review sub-agent.

Run with: pytest -m eval tests/eval/test_self_review_eval.py -v

Tests that the self-review agent is conservative — it should NOT remove more
than 20% of legitimate, well-formed job listings. Requires API keys.
"""

from __future__ import annotations

import pytest

from src.agent.self_review import self_review
from src.config import Config
from src.models import ClassifiedJob, SkillPortrait

pytestmark = pytest.mark.eval


# ---------------------------------------------------------------------------
# Test data — 10 well-formed classified jobs (mix of AI and non-AI)
# ---------------------------------------------------------------------------

def _make_job(
    idx: int,
    title: str,
    company: str,
    description: str,
    *,
    is_ai: bool = True,
    tags: list[str] | None = None,
    domain: str | None = "NLP",
) -> ClassifiedJob:
    return ClassifiedJob(
        source="eval",
        title=title,
        company=company,
        url=f"https://example.com/eval/sr_{idx}",
        unique_hash=f"sr_{idx:03d}",
        location="上海",
        description=description,
        requirements="Python, PyTorch",
        is_ai_engineer=is_ai,
        is_new_grad_or_intern=False,
        tech_tags=tags or ["Python", "PyTorch"],
        skill_portrait=SkillPortrait(
            core_skills=["Python"], nice_to_have=["Kubernetes"], domain=domain
        ),
        reason="eval test sample",
    )


LEGITIMATE_JOBS: list[ClassifiedJob] = [
    _make_job(
        1,
        "NLP算法工程师",
        "字节跳动",
        "负责大语言模型的训练和推理优化，参与Prompt Engineering和RLHF研究。"
        "设计高效的文本处理pipeline，支持多语言场景。",
    ),
    _make_job(
        2,
        "机器学习工程师",
        "阿里巴巴",
        "负责推荐系统核心算法的研发与优化，包括召回、粗排、精排模型。"
        "利用深度学习提升推荐效果和用户体验。",
        tags=["Python", "TensorFlow", "Spark"],
        domain="RecSys",
    ),
    _make_job(
        3,
        "计算机视觉算法工程师",
        "商汤科技",
        "负责目标检测、图像分割算法的研发，将模型部署到边缘设备。"
        "使用ONNX/TensorRT进行模型加速优化。",
        tags=["Python", "PyTorch", "OpenCV", "ONNX"],
        domain="CV",
    ),
    _make_job(
        4,
        "AI平台工程师",
        "腾讯",
        "负责AI训练平台的建设，支持大规模分布式训练。"
        "优化GPU集群调度和资源利用率。",
        tags=["Python", "Kubernetes", "CUDA"],
        domain="MLOps",
    ),
    _make_job(
        5,
        "数据科学家",
        "美团",
        "负责配送时效预估模型的研发，利用时空数据建模。"
        "设计AB测试方案评估模型效果。",
        tags=["Python", "XGBoost", "SQL"],
        domain="Data Science",
    ),
    _make_job(
        6,
        "语音算法工程师",
        "科大讯飞",
        "负责语音识别和语音合成算法的研发与优化。"
        "探索端到端语音模型的前沿技术。",
        tags=["Python", "PyTorch", "Kaldi"],
        domain="Speech",
    ),
    _make_job(
        7,
        "强化学习研究员",
        "华为",
        "负责自动驾驶决策规划中的强化学习算法研究。"
        "设计仿真环境并进行大规模策略训练。",
        tags=["Python", "PyTorch", "Ray"],
        domain="RL",
    ),
    _make_job(
        8,
        "前端开发工程师",
        "京东",
        "负责京东商城前端页面的开发和维护，使用React和TypeScript。"
        "参与前端性能优化和组件库建设。",
        is_ai=False,
        tags=["React", "TypeScript", "Node.js"],
        domain=None,
    ),
    _make_job(
        9,
        "GenAI应用工程师",
        "百度",
        "负责基于大语言模型的企业应用开发，包括RAG、Agent、知识库。"
        "与产品团队紧密协作，落地AI产品。",
        tags=["Python", "LangChain", "LLM"],
        domain="GenAI",
    ),
    _make_job(
        10,
        "图算法工程师",
        "蚂蚁集团",
        "负责图神经网络在风控场景的应用，包括欺诈检测和关系挖掘。"
        "设计高效的图计算框架。",
        tags=["Python", "PyTorch", "DGL"],
        domain="Graph ML",
    ),
]


@pytest.fixture()
def real_config() -> Config:
    """Config using the real LLM (no mock)."""
    return Config()


class TestSelfReviewCullingRate:
    """Self-review should be conservative — culling rate must be < 20%."""

    async def test_culling_rate_under_20_percent(self, real_config: Config) -> None:
        """Feed 10 legitimate jobs and verify < 20% are flagged for removal."""
        remove_ids = await self_review(LEGITIMATE_JOBS, config=real_config)
        culling_rate = len(remove_ids) / len(LEGITIMATE_JOBS)
        assert culling_rate < 0.20, (
            f"Culling rate {culling_rate:.0%} >= 20% — self-review is too aggressive. "
            f"Removed {len(remove_ids)}/{len(LEGITIMATE_JOBS)}: {remove_ids}"
        )

    async def test_does_not_remove_clear_ai_jobs(self, real_config: Config) -> None:
        """AI jobs with complete descriptions should not be removed."""
        ai_jobs = [j for j in LEGITIMATE_JOBS if j.is_ai_engineer]
        remove_ids = await self_review(ai_jobs, config=real_config)
        culling_rate = len(remove_ids) / len(ai_jobs)
        assert culling_rate < 0.20, (
            f"Removed {len(remove_ids)}/{len(ai_jobs)} AI jobs — "
            f"self-review should not cull well-formed AI postings: {remove_ids}"
        )

    async def test_empty_input_returns_empty(self, real_config: Config) -> None:
        """Empty input should return empty list (no LLM call needed)."""
        remove_ids = await self_review([], config=real_config)
        assert remove_ids == []
