"""Real-LLM evaluation for the query expander sub-agent.

Run with: pytest -m eval tests/eval/test_query_expander_eval.py -v

These tests hit a real LLM (configured in config.yaml) and validate
that query expansion produces meaningful keyword variants. Requires API keys.
"""

from __future__ import annotations

import pytest

from src.agent.query_expander import expand_query
from src.config import Config

pytestmark = pytest.mark.eval


@pytest.fixture()
def real_config() -> Config:
    """Config using the real LLM (no mock)."""
    return Config()


class TestQueryExpansionQuality:
    """Evaluate expansion quality with a real LLM."""

    async def test_ai_engineer_expands_to_5_plus_variants(self, real_config: Config) -> None:
        """'AI Engineer' should produce >= 5 meaningful variants."""
        keywords = await expand_query("AI Engineer", config=real_config)
        assert len(keywords) >= 5, (
            f"Expected >= 5 keywords for 'AI Engineer', got {len(keywords)}: {keywords}"
        )

    async def test_ai_engineer_has_chinese_variants(self, real_config: Config) -> None:
        """Expansion should include Chinese keywords."""
        keywords = await expand_query("AI Engineer", config=real_config)
        has_chinese = any(any("\u4e00" <= c <= "\u9fff" for c in kw) for kw in keywords)
        assert has_chinese, f"No Chinese keywords found in: {keywords}"

    async def test_ai_engineer_has_english_variants(self, real_config: Config) -> None:
        """Expansion should include English keywords."""
        keywords = await expand_query("AI工程师 校招", config=real_config)
        has_english = any(any(c.isascii() and c.isalpha() for c in kw) for kw in keywords)
        assert has_english, f"No English keywords found in: {keywords}"

    async def test_intern_query_includes_level_variants(self, real_config: Config) -> None:
        """Queries mentioning internship should expand level-related terms."""
        keywords = await expand_query("NLP算法实习生", config=real_config)
        joined = " ".join(keywords).lower()
        has_level = any(
            term in joined for term in ["实习", "intern", "校招", "应届", "junior", "entry"]
        )
        assert has_level, f"No experience-level variants found in: {keywords}"

    async def test_data_science_expands_meaningfully(self, real_config: Config) -> None:
        """'数据科学 实习' should produce diverse keywords."""
        keywords = await expand_query("数据科学 实习", config=real_config)
        assert len(keywords) >= 5, (
            f"Expected >= 5 keywords for '数据科学 实习', got {len(keywords)}: {keywords}"
        )
        # Should not just repeat the original query
        assert not all(kw in ("数据科学", "实习") for kw in keywords)
