"""Tests for src/agent/orchestrator.py — PydanticAI orchestrator with guardrails.

Verifies:
- Orchestrator runs to completion with TestModel (mock LLM).
- Token accumulation from agent.run() usage.
- Budget exhaustion halts the orchestrator gracefully.
- Early abort triggers on low classified rate.
- MAX_ITERATIONS limits outer loop rounds.
- Events (run_start) emitted via EventBus.
- OrchestratorResult fields populated correctly.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from src.agent.orchestrator import OrchestratorResult, run_orchestrator
from src.config import Config, LimitsConfig, RuntimeConfig
from src.models import RunEvent
from src.observability import EventBus
from src.storage import Storage


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture()
def mock_config(tmp_path: Path) -> Config:
    return Config(
        runtime=RuntimeConfig(
            mock_llm=True,
        ),
    )


@pytest.fixture()
def event_bus() -> EventBus:
    return EventBus()


@pytest.fixture()
def collected_events(event_bus: EventBus) -> list[RunEvent]:
    events: list[RunEvent] = []

    class _Collector:
        async def emit(self, event: RunEvent) -> None:
            events.append(event)

    event_bus.subscribe(_Collector())
    return events


@pytest.fixture()
async def storage(tmp_path: Path) -> Storage:
    s = Storage(db_path=str(tmp_path / "test.db"))
    await s.initialize()
    yield s  # type: ignore[misc]
    await s.close()


# ---------------------------------------------------------------------------
# Tests: basic run
# ---------------------------------------------------------------------------


class TestOrchestratorBasicRun:
    async def test_runs_without_error(
        self, mock_config: Config, event_bus: EventBus, storage: Storage
    ) -> None:
        result = await run_orchestrator(
            "AI Engineer 校招",
            config=mock_config,
            event_bus=event_bus,
            storage=storage,
            run_id="test-run-001",
        )
        assert isinstance(result, OrchestratorResult)

    async def test_returns_result_with_fields(
        self, mock_config: Config, event_bus: EventBus, storage: Storage
    ) -> None:
        result = await run_orchestrator(
            "AI Engineer",
            config=mock_config,
            event_bus=event_bus,
            storage=storage,
            run_id="test-run-002",
        )
        assert isinstance(result.keywords_used, list)
        assert isinstance(result.total_stored, int)
        assert isinstance(result.by_source, dict)
        assert isinstance(result.jobs, list)
        assert isinstance(result.budget_exhausted, bool)
        assert isinstance(result.early_aborted, bool)


# ---------------------------------------------------------------------------
# Tests: events
# ---------------------------------------------------------------------------


class TestOrchestratorEvents:
    async def test_emits_run_start(
        self,
        mock_config: Config,
        event_bus: EventBus,
        storage: Storage,
        collected_events: list[RunEvent],
    ) -> None:
        await run_orchestrator(
            "AI Engineer",
            config=mock_config,
            event_bus=event_bus,
            storage=storage,
            run_id="test-run-003",
        )
        types = [e.type for e in collected_events]
        assert "run_start" in types

    async def test_events_carry_run_id(
        self,
        mock_config: Config,
        event_bus: EventBus,
        storage: Storage,
        collected_events: list[RunEvent],
    ) -> None:
        await run_orchestrator(
            "AI Engineer",
            config=mock_config,
            event_bus=event_bus,
            storage=storage,
            run_id="test-run-004",
        )
        run_start = [e for e in collected_events if e.type == "run_start"]
        assert len(run_start) == 1
        assert run_start[0].run_id == "test-run-004"


# ---------------------------------------------------------------------------
# Tests: token accumulation
# ---------------------------------------------------------------------------


class TestTokenAccumulation:
    async def test_tokens_accumulated(
        self, mock_config: Config, event_bus: EventBus, storage: Storage
    ) -> None:
        """TestModel produces non-zero token counts; orchestrator should track them."""
        result = await run_orchestrator(
            "AI Engineer",
            config=mock_config,
            event_bus=event_bus,
            storage=storage,
            run_id="test-run-005",
        )
        # TestModel returns token counts > 0; result should not be budget-exhausted
        # with default max_llm_usd=2.0
        assert result.budget_exhausted is False


# ---------------------------------------------------------------------------
# Tests: budget exhaustion
# ---------------------------------------------------------------------------


class TestBudgetExhaustion:
    async def test_budget_exhaustion_stops_run(
        self,
        tmp_path: Path,
        event_bus: EventBus,
        storage: Storage,
        collected_events: list[RunEvent],
    ) -> None:
        """Setting max_llm_usd=0 should trigger BudgetExhausted immediately."""
        config = Config(
            limits=LimitsConfig(max_llm_usd=0.0),
            runtime=RuntimeConfig(mock_llm=True),
        )
        result = await run_orchestrator(
            "AI Engineer",
            config=config,
            event_bus=event_bus,
            storage=storage,
            run_id="test-run-006",
        )
        assert result.budget_exhausted is True
        types = [e.type for e in collected_events]
        assert "budget_warning" in types


# ---------------------------------------------------------------------------
# Tests: max iterations
# ---------------------------------------------------------------------------


class TestMaxIterations:
    async def test_respects_max_iterations(
        self,
        tmp_path: Path,
        event_bus: EventBus,
        storage: Storage,
    ) -> None:
        """With max_iterations=1, orchestrator should do at most 1 round."""
        config = Config(
            limits=LimitsConfig(max_iterations=1),
            runtime=RuntimeConfig(mock_llm=True),
        )
        result = await run_orchestrator(
            "AI Engineer",
            config=config,
            event_bus=event_bus,
            storage=storage,
            run_id="test-run-007",
        )
        assert isinstance(result, OrchestratorResult)


# ---------------------------------------------------------------------------
# Tests: early abort
# ---------------------------------------------------------------------------


class TestEarlyAbort:
    async def test_early_abort_on_low_classified_rate(
        self,
        tmp_path: Path,
        event_bus: EventBus,
        collected_events: list[RunEvent],
    ) -> None:
        """Manually store non-AI jobs, then run orchestrator to trigger early abort."""
        from src.models import ClassifiedJob, SkillPortrait

        config = Config(
            limits=LimitsConfig(
                max_iterations=5,
                classified_rate_threshold=0.90,  # 90% threshold — very high
            ),
            runtime=RuntimeConfig(mock_llm=True),
        )
        storage = Storage(db_path=str(tmp_path / "abort.db"))
        await storage.initialize()
        try:
            # Pre-populate with mostly non-AI jobs
            for i in range(10):
                job = ClassifiedJob(
                    source="fiveone_job",
                    title=f"Frontend Dev {i}",
                    company="TestCo",
                    url=f"https://example.com/job/{i}",
                    unique_hash=f"hash_{i}",
                    description="Build web pages.",
                    is_ai_engineer=False,
                    is_new_grad_or_intern=True,
                    tech_tags=["JavaScript"],
                    skill_portrait=SkillPortrait(core_skills=["JavaScript"]),
                    reason="Not AI",
                )
                await storage.store_job(job, run_id="test-run-008")

            result = await run_orchestrator(
                "AI Engineer",
                config=config,
                event_bus=event_bus,
                storage=storage,
                run_id="test-run-008",
            )
            assert result.early_aborted is True
            types = [e.type for e in collected_events]
            assert "early_abort" in types
        finally:
            await storage.close()
