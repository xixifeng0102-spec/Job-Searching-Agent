"""Guardrails — budget cap, empty-state abort, dry-run gate.

These checks run after each LLM round in the orchestrator to enforce
resource limits and early-exit conditions.
"""

from __future__ import annotations

from src.agent.pricing import TokenAccumulator
from src.config import Config


class BudgetExhausted(Exception):
    """Raised when cumulative LLM spend exceeds config.limits.max_llm_usd."""


class EarlyAbort(Exception):
    """Raised when classified job rate is too low after round 2."""


class GuardrailsChecker:
    """Stateless checker — call after each orchestrator round."""

    def __init__(
        self,
        *,
        config: Config,
        accumulator: TokenAccumulator,
        dry_run: bool = False,
    ) -> None:
        self._config = config
        self._accumulator = accumulator
        self._dry_run = dry_run

    @property
    def is_dry_run(self) -> bool:
        return self._dry_run

    def check_budget(self) -> None:
        """Raise ``BudgetExhausted`` if cumulative cost exceeds the cap."""
        if self._accumulator.total_usd >= self._config.limits.max_llm_usd:
            raise BudgetExhausted(
                f"LLM budget exhausted: ${self._accumulator.total_usd:.4f} "
                f">= cap ${self._config.limits.max_llm_usd:.2f}"
            )

    def check_empty_state(
        self,
        *,
        round_number: int,
        total_jobs: int,
        classified_jobs: int,
    ) -> None:
        """Raise ``EarlyAbort`` if classified rate is below threshold after round 2."""
        if round_number < 2:
            return
        if total_jobs == 0:
            return
        rate = classified_jobs / total_jobs
        if rate < self._config.limits.classified_rate_threshold:
            raise EarlyAbort(
                f"Early abort: classified rate {rate:.1%} < "
                f"{self._config.limits.classified_rate_threshold:.0%} "
                f"after round {round_number}"
            )
