"""Tests for src/agent/query_expander.py — query expansion sub-agent.

All tests use PydanticAI TestModel (mock LLM). Real LLM eval lives in tests/eval/.
"""

from __future__ import annotations

import pytest

from src.agent.query_expander import ExpansionResult, expand_query
from src.config import Config, RuntimeConfig


@pytest.fixture()
def mock_config() -> Config:
    """Config with mock_llm=True so TestModel is used."""
    return Config(runtime=RuntimeConfig(mock_llm=True))


class TestExpandQuery:
    """Test the expand_query async function."""

    async def test_returns_list_of_strings(self, mock_config: Config) -> None:
        result = await expand_query("AI Engineer 校招", config=mock_config)
        assert isinstance(result, list)
        assert all(isinstance(k, str) for k in result)

    async def test_returns_non_empty(self, mock_config: Config) -> None:
        result = await expand_query("数据科学 实习", config=mock_config)
        assert len(result) >= 3  # min_length enforced by schema

    async def test_different_queries_work(self, mock_config: Config) -> None:
        """expand_query handles various query styles without error."""
        queries = [
            "AI Engineer 校招",
            "机器学习 实习",
            "NLP算法工程师",
            "computer vision intern",
        ]
        for q in queries:
            result = await expand_query(q, config=mock_config)
            assert isinstance(result, list)
            assert len(result) >= 3


class TestExpansionResult:
    """Test the internal ExpansionResult model."""

    def test_round_trip(self) -> None:
        er = ExpansionResult(keywords=["AI工程师", "ML Engineer", "算法工程师", "人工智能", "机器学习"])
        data = er.model_dump()
        restored = ExpansionResult.model_validate(data)
        assert restored == er

    def test_min_length_enforced(self) -> None:
        with pytest.raises(Exception):
            ExpansionResult(keywords=["one", "two"])  # below min_length=3

    def test_max_length_enforced(self) -> None:
        with pytest.raises(Exception):
            ExpansionResult(keywords=[f"kw{i}" for i in range(20)])  # above max_length=15
