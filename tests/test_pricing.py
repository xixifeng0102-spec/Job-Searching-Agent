"""Tests for src/agent/pricing.py — local token cost accounting."""

from __future__ import annotations

from src.agent.pricing import PRICING_TABLE, TokenAccumulator


class TestPricingTable:
    def test_covers_deepseek(self) -> None:
        assert "deepseek:deepseek-chat" in PRICING_TABLE

    def test_covers_openai(self) -> None:
        assert "openai:gpt-4o-mini" in PRICING_TABLE

    def test_covers_anthropic(self) -> None:
        assert any(k.startswith("anthropic:") for k in PRICING_TABLE)

    def test_covers_qwen(self) -> None:
        assert any(k.startswith("qwen:") for k in PRICING_TABLE)

    def test_covers_glm(self) -> None:
        assert any(k.startswith("glm:") for k in PRICING_TABLE)

    def test_covers_kimi(self) -> None:
        assert any(k.startswith("kimi:") for k in PRICING_TABLE)

    def test_entry_has_required_keys(self) -> None:
        for model, entry in PRICING_TABLE.items():
            assert "input_usd_per_token" in entry, f"{model} missing input price"
            assert "output_usd_per_token" in entry, f"{model} missing output price"
            assert entry["input_usd_per_token"] > 0
            assert entry["output_usd_per_token"] > 0


class TestTokenAccumulator:
    def test_initial_cost_zero(self) -> None:
        acc = TokenAccumulator("deepseek:deepseek-chat")
        assert acc.total_usd == 0.0

    def test_add_usage(self) -> None:
        acc = TokenAccumulator("deepseek:deepseek-chat")
        acc.add(input_tokens=1000, output_tokens=500)
        assert acc.total_usd > 0.0

    def test_accumulates_multiple_calls(self) -> None:
        acc = TokenAccumulator("deepseek:deepseek-chat")
        acc.add(input_tokens=1000, output_tokens=500)
        first = acc.total_usd
        acc.add(input_tokens=1000, output_tokens=500)
        assert acc.total_usd > first
        assert abs(acc.total_usd - 2 * first) < 1e-12

    def test_unknown_model_uses_fallback(self) -> None:
        acc = TokenAccumulator("unknown:model-xyz")
        acc.add(input_tokens=1000, output_tokens=500)
        assert acc.total_usd > 0.0  # should use fallback pricing, not crash
