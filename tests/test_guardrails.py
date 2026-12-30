"""Tests for src/agent/guardrails.py — budget cap, empty-state abort, dry-run."""

from __future__ import annotations

import pytest

from src.agent.guardrails import BudgetExhausted, EarlyAbort, GuardrailsChecker
from src.agent.pricing import TokenAccumulator
from src.config import Config, LimitsConfig


@pytest.fixture()
def config() -> Config:
    return Config(limits=LimitsConfig(max_llm_usd=0.01, classified_rate_threshold=0.10))


@pytest.fixture()
def accumulator() -> TokenAccumulator:
    return TokenAccumulator("deepseek:deepseek-chat")


class TestBudgetExhausted:
    def test_raises_when_over_budget(self, config: Config, accumulator: TokenAccumulator) -> None:
        checker = GuardrailsChecker(config=config, accumulator=accumulator)
        # Pump tokens to exceed the tiny $0.01 budget
        accumulator.add(input_tokens=10_000_000, output_tokens=10_000_000)
        with pytest.raises(BudgetExhausted):
            checker.check_budget()

    def test_no_raise_within_budget(self, config: Config, accumulator: TokenAccumulator) -> None:
        checker = GuardrailsChecker(config=config, accumulator=accumulator)
        accumulator.add(input_tokens=1, output_tokens=1)
        checker.check_budget()  # should not raise


class TestEmptyStateAbort:
    def test_raises_when_rate_too_low_after_round_2(self, config: Config, accumulator: TokenAccumulator) -> None:
        checker = GuardrailsChecker(config=config, accumulator=accumulator)
        # After round 2 with 0 classified out of 20 total
        with pytest.raises(EarlyAbort):
            checker.check_empty_state(round_number=3, total_jobs=20, classified_jobs=0)

    def test_no_raise_before_round_2(self, config: Config, accumulator: TokenAccumulator) -> None:
        checker = GuardrailsChecker(config=config, accumulator=accumulator)
        # Round 1 — too early to abort
        checker.check_empty_state(round_number=1, total_jobs=20, classified_jobs=0)

    def test_no_raise_when_rate_above_threshold(self, config: Config, accumulator: TokenAccumulator) -> None:
        checker = GuardrailsChecker(config=config, accumulator=accumulator)
        checker.check_empty_state(round_number=3, total_jobs=20, classified_jobs=5)

    def test_no_raise_when_zero_total(self, config: Config, accumulator: TokenAccumulator) -> None:
        checker = GuardrailsChecker(config=config, accumulator=accumulator)
        # Zero total jobs — skip check (division by zero guard)
        checker.check_empty_state(round_number=3, total_jobs=0, classified_jobs=0)


class TestDryRun:
    def test_is_dry_run_false_by_default(self) -> None:
        cfg = Config()
        checker = GuardrailsChecker(config=cfg, accumulator=TokenAccumulator("deepseek:deepseek-chat"))
        assert checker.is_dry_run is False

    def test_is_dry_run_from_runtime_config(self) -> None:
        from src.config import RuntimeConfig

        cfg = Config(runtime=RuntimeConfig(mock_llm=True))
        checker = GuardrailsChecker(config=cfg, accumulator=TokenAccumulator("deepseek:deepseek-chat"), dry_run=True)
        assert checker.is_dry_run is True
