"""Real-LLM evaluation for the classifier sub-agent.

Run with: pytest -m eval tests/eval/test_classifier_eval.py -v

These tests hit a real LLM (configured in config.yaml) and validate
classification accuracy against golden samples. Requires API keys.
"""

from __future__ import annotations

import pytest

from src.agent.classifier import classify_job
from src.config import Config
from src.models import JobDetail

pytestmark = pytest.mark.eval


# ---------------------------------------------------------------------------
# Golden samples — at least 5 with expected classification
# ---------------------------------------------------------------------------

GOLDEN_SAMPLES: list[tuple[JobDetail, bool, bool]] = [
    # (job, expected_is_ai_engineer, expected_is_new_grad_or_intern)
    (
        JobDetail(
            source="eval",
            title="AI工程师",
            company="字节跳动",
            url="https://example.com/eval/1",
            unique_hash="eval_001",
            location="上海",
            salary="15-25K",
            description=(
                "负责AI模型的研发和优化，包括NLP、CV、推荐系统等方向。"
                "设计和实现高效的数据处理pipeline。参与大规模分布式训练系统的建设。"
            ),
            requirements=(
                "熟悉Python、PyTorch/TensorFlow等深度学习框架。"
                "了解Transformer、BERT、GPT等主流模型架构。1-3年经验。"
            ),
        ),
        True,   # is_ai_engineer
        False,  # is_new_grad_or_intern (1-3 years)
    ),
    (
        JobDetail(
            source="eval",
            title="NLP算法实习生",
            company="阿里巴巴",
            url="https://example.com/eval/2",
            unique_hash="eval_002",
            location="杭州",
            description=(
                "参与NLP相关项目研发，包括文本分类、情感分析、命名实体识别等。"
                "使用大语言模型进行prompt engineering和fine-tuning。"
            ),
            requirements="在读硕士或博士，熟悉Python和PyTorch，了解BERT/GPT等预训练模型。",
        ),
        True,   # is_ai_engineer
        True,   # is_new_grad_or_intern (实习生)
    ),
    (
        JobDetail(
            source="eval",
            title="前端开发工程师",
            company="美团",
            url="https://example.com/eval/3",
            unique_hash="eval_003",
            location="北京",
            description=(
                "负责美团外卖商家端Web前端开发，使用React和TypeScript构建高性能用户界面。"
                "参与前端工程化建设，优化构建流程和开发体验。"
            ),
            requirements="精通JavaScript/TypeScript，熟悉React生态，了解Node.js，2年以上前端开发经验。",
        ),
        False,  # is_ai_engineer (frontend)
        False,  # is_new_grad_or_intern
    ),
    (
        JobDetail(
            source="eval",
            title="机器学习工程师（校招）",
            company="腾讯",
            url="https://example.com/eval/4",
            unique_hash="eval_004",
            location="深圳",
            description=(
                "负责推荐系统算法研发，使用深度学习模型优化推荐效果。"
                "参与AB测试和模型上线部署。"
            ),
            requirements="2025届应届毕业生，计算机相关专业硕士及以上，熟悉TensorFlow/PyTorch。",
        ),
        True,   # is_ai_engineer
        True,   # is_new_grad_or_intern (校招 + 应届)
    ),
    (
        JobDetail(
            source="eval",
            title="市场营销经理",
            company="某快消品公司",
            url="https://example.com/eval/5",
            unique_hash="eval_005",
            location="广州",
            description="负责品牌推广策略制定和执行，管理营销团队，策划线上线下市场活动。",
            requirements="本科学历，市场营销专业优先，5年以上品牌推广经验。",
        ),
        False,  # is_ai_engineer (marketing)
        False,  # is_new_grad_or_intern
    ),
    (
        JobDetail(
            source="eval",
            title="计算机视觉算法工程师",
            company="商汤科技",
            url="https://example.com/eval/6",
            unique_hash="eval_006",
            location="上海",
            description=(
                "负责目标检测、图像分割、OCR等计算机视觉算法的研发与优化。"
                "将算法部署到边缘设备（ONNX/TensorRT）。"
            ),
            requirements="熟悉OpenCV、PyTorch，了解ResNet/YOLO/ViT等模型架构，1-3年相关经验。",
        ),
        True,   # is_ai_engineer (CV)
        False,  # is_new_grad_or_intern
    ),
]


@pytest.fixture()
def real_config() -> Config:
    """Config using the real LLM (no mock)."""
    return Config()


class TestClassifierAccuracy:
    """Golden-sample accuracy must be >= 80%."""

    async def test_is_ai_engineer_accuracy(self, real_config: Config) -> None:
        correct = 0
        total = len(GOLDEN_SAMPLES)
        misses: list[str] = []

        for job, expected_ai, _expected_grad in GOLDEN_SAMPLES:
            result = await classify_job(job, config=real_config)
            if result.is_ai_engineer == expected_ai:
                correct += 1
            else:
                misses.append(
                    f"  {job.title}: expected is_ai_engineer={expected_ai}, "
                    f"got {result.is_ai_engineer} (reason: {result.reason})"
                )

        accuracy = correct / total
        assert accuracy >= 0.80, (
            f"is_ai_engineer accuracy {accuracy:.0%} < 80% "
            f"({correct}/{total})\nMisses:\n" + "\n".join(misses)
        )

    async def test_is_new_grad_accuracy(self, real_config: Config) -> None:
        correct = 0
        total = len(GOLDEN_SAMPLES)
        misses: list[str] = []

        for job, _expected_ai, expected_grad in GOLDEN_SAMPLES:
            result = await classify_job(job, config=real_config)
            if result.is_new_grad_or_intern == expected_grad:
                correct += 1
            else:
                misses.append(
                    f"  {job.title}: expected is_new_grad_or_intern={expected_grad}, "
                    f"got {result.is_new_grad_or_intern}"
                )

        accuracy = correct / total
        assert accuracy >= 0.80, (
            f"is_new_grad_or_intern accuracy {accuracy:.0%} < 80% "
            f"({correct}/{total})\nMisses:\n" + "\n".join(misses)
        )

    async def test_tech_tags_nonempty_for_ai_jobs(self, real_config: Config) -> None:
        """AI jobs should have at least one tech tag extracted."""
        for job, expected_ai, _ in GOLDEN_SAMPLES:
            if not expected_ai:
                continue
            result = await classify_job(job, config=real_config)
            assert len(result.tech_tags) > 0, (
                f"{job.title}: AI job should have tech_tags but got empty list"
            )

    async def test_skill_portrait_domain_for_ai_jobs(self, real_config: Config) -> None:
        """AI jobs should have a domain in skill_portrait."""
        for job, expected_ai, _ in GOLDEN_SAMPLES:
            if not expected_ai:
                continue
            result = await classify_job(job, config=real_config)
            assert result.skill_portrait.domain is not None, (
                f"{job.title}: AI job should have skill_portrait.domain"
            )
