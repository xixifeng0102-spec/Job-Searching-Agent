"""Real-LLM evaluation for the orchestrator — deadlock / hang detection.

Run with: pytest -m eval tests/eval/test_orchestrator_eval.py -v

Runs the orchestrator 10 times with mock-llm + fixtures to verify
the full async pipeline (EventBus → tools → storage → iteration loop)
doesn't deadlock. Sub-agent LLM quality is tested separately in
test_classifier_eval.py and test_query_expander_eval.py.

Requires API keys (used by other eval tests in this module).
"""

from __future__ import annotations

import asyncio
import tempfile
import uuid
from pathlib import Path

import pytest

from src.agent.orchestrator import run_orchestrator
from src.config import Config, LimitsConfig, RuntimeConfig
from src.observability import EventBus
from src.storage import Storage

pytestmark = pytest.mark.eval

FIXTURES_DIR = Path(__file__).resolve().parent.parent / "fixtures"
TIMEOUT_SECONDS = 30  # mock-llm runs should be fast


@pytest.fixture()
def mock_config() -> Config:
    """Config: mock LLM + fixtures — tests pipeline mechanics, not LLM quality."""
    return Config(
        sources=["fiveone_job"],
        limits=LimitsConfig(max_iterations=3),
        runtime=RuntimeConfig(
            fixtures_dir=FIXTURES_DIR,
            mock_llm=True,
        ),
    )


async def _single_run(config: Config, label: str) -> None:
    """Execute one orchestrator run with a timeout."""
    run_id = uuid.uuid4().hex[:12]
    event_bus = EventBus()

    with tempfile.TemporaryDirectory() as tmpdir:
        db_path = str(Path(tmpdir) / f"eval_{label}.db")
        storage = Storage(db_path=db_path)
        await storage.initialize()

        try:
            result = await asyncio.wait_for(
                run_orchestrator(
                    "AI Engineer 校招",
                    config=config,
                    event_bus=event_bus,
                    storage=storage,
                    run_id=run_id,
                ),
                timeout=TIMEOUT_SECONDS,
            )

            # Basic sanity: orchestrator returned without hanging
            assert result is not None, f"Run {label}: orchestrator returned None"
        finally:
            await storage.close()


class TestOrchestratorNoDeadlock:
    """Orchestrator must complete 10 short runs without hanging."""

    async def test_10_sequential_runs_complete(self, mock_config: Config) -> None:
        """Run the orchestrator 10 times sequentially — none should deadlock."""
        for i in range(10):
            await _single_run(mock_config, label=f"run_{i}")

    async def test_single_run_returns_result(self, mock_config: Config) -> None:
        """A single orchestrator run should return a well-formed result."""
        run_id = uuid.uuid4().hex[:12]
        event_bus = EventBus()

        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = str(Path(tmpdir) / "eval_single.db")
            storage = Storage(db_path=db_path)
            await storage.initialize()

            try:
                result = await asyncio.wait_for(
                    run_orchestrator(
                        "AI Engineer 校招",
                        config=mock_config,
                        event_bus=event_bus,
                        storage=storage,
                        run_id=run_id,
                    ),
                    timeout=TIMEOUT_SECONDS,
                )

                assert result is not None
                assert result.total_stored >= 0
                assert isinstance(result.by_source, dict)
                assert isinstance(result.jobs, list)
            finally:
                await storage.close()
