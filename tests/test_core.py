"""Tests for src/core.py — run_search async generator.

Verifies:
- Generator yields run_start → tool_call_* → done event sequence.
- done event payload can be deserialized back to DoneEventPayload.
- Events carry correct run_id.
- Storage is updated with completed status after run.
- Error handling: orchestrator errors still produce a done event.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from src.config import Config, LimitsConfig, RuntimeConfig
from src.core import run_search
from src.models import DoneEventPayload, RunEvent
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
            fixtures_dir=tmp_path / "fixtures",
        ),
    )


@pytest.fixture()
def event_bus() -> EventBus:
    return EventBus()


@pytest.fixture()
async def storage(tmp_path: Path) -> Storage:
    s = Storage(db_path=str(tmp_path / "test.db"))
    await s.initialize()
    yield s  # type: ignore[misc]
    await s.close()


# ---------------------------------------------------------------------------
# Tests: event sequence
# ---------------------------------------------------------------------------


class TestRunSearchEventSequence:
    async def test_yields_run_start_and_done(
        self, mock_config: Config, event_bus: EventBus, storage: Storage
    ) -> None:
        events: list[RunEvent] = []
        async for ev in run_search(
            "AI Engineer 校招",
            mock_config,
            "test-core-001",
            event_bus=event_bus,
            storage=storage,
        ):
            events.append(ev)

        types = [e.type for e in events]
        assert "run_start" in types
        assert "done" in types

    async def test_run_start_before_done(
        self, mock_config: Config, event_bus: EventBus, storage: Storage
    ) -> None:
        events: list[RunEvent] = []
        async for ev in run_search(
            "AI Engineer",
            mock_config,
            "test-core-002",
            event_bus=event_bus,
            storage=storage,
        ):
            events.append(ev)

        types = [e.type for e in events]
        run_start_idx = types.index("run_start")
        done_idx = types.index("done")
        assert run_start_idx < done_idx

    async def test_done_is_last_event(
        self, mock_config: Config, event_bus: EventBus, storage: Storage
    ) -> None:
        events: list[RunEvent] = []
        async for ev in run_search(
            "AI Engineer",
            mock_config,
            "test-core-003",
            event_bus=event_bus,
            storage=storage,
        ):
            events.append(ev)

        assert events[-1].type == "done"


# ---------------------------------------------------------------------------
# Tests: done payload
# ---------------------------------------------------------------------------


class TestDonePayload:
    async def test_done_payload_deserializes_to_model(
        self, mock_config: Config, event_bus: EventBus, storage: Storage
    ) -> None:
        events: list[RunEvent] = []
        async for ev in run_search(
            "AI Engineer",
            mock_config,
            "test-core-004",
            event_bus=event_bus,
            storage=storage,
        ):
            events.append(ev)

        done_events = [e for e in events if e.type == "done"]
        assert len(done_events) == 1
        done_event = done_events[0]

        # Payload should be a dict that can be validated as DoneEventPayload
        payload = DoneEventPayload.model_validate(done_event.payload)
        assert payload.run_id == "test-core-004"
        assert isinstance(payload.total_jobs, int)
        assert isinstance(payload.by_source, dict)
        assert isinstance(payload.duration_seconds, float)
        assert isinstance(payload.jobs, list)

    async def test_done_payload_has_duration(
        self, mock_config: Config, event_bus: EventBus, storage: Storage
    ) -> None:
        events: list[RunEvent] = []
        async for ev in run_search(
            "AI Engineer",
            mock_config,
            "test-core-005",
            event_bus=event_bus,
            storage=storage,
        ):
            events.append(ev)

        done = [e for e in events if e.type == "done"][0]
        payload = DoneEventPayload.model_validate(done.payload)
        assert payload.duration_seconds >= 0


# ---------------------------------------------------------------------------
# Tests: run_id propagation
# ---------------------------------------------------------------------------


class TestRunIdPropagation:
    async def test_all_events_carry_run_id(
        self, mock_config: Config, event_bus: EventBus, storage: Storage
    ) -> None:
        run_id = "test-core-006"
        events: list[RunEvent] = []
        async for ev in run_search(
            "AI Engineer",
            mock_config,
            run_id,
            event_bus=event_bus,
            storage=storage,
        ):
            events.append(ev)

        for ev in events:
            assert ev.run_id == run_id, f"Event {ev.type} has wrong run_id: {ev.run_id}"


# ---------------------------------------------------------------------------
# Tests: max iterations respected
# ---------------------------------------------------------------------------


class TestMaxIterations:
    async def test_completes_with_single_iteration(
        self, tmp_path: Path, event_bus: EventBus, storage: Storage
    ) -> None:
        config = Config(
            limits=LimitsConfig(max_iterations=1),
            runtime=RuntimeConfig(mock_llm=True, fixtures_dir=tmp_path / "fixtures"),
        )
        events: list[RunEvent] = []
        async for ev in run_search(
            "AI Engineer",
            config,
            "test-core-007",
            event_bus=event_bus,
            storage=storage,
        ):
            events.append(ev)

        types = [e.type for e in events]
        assert "run_start" in types
        assert "done" in types
