"""Tests for src/agent/tools.py — 6 PydanticAI tools with EventBus integration.

Verifies:
- Each tool emits tool_call_start / tool_call_end events via EventBus.
- Errors inside tools emit an 'error' event and do NOT propagate uncaught.
- Tools return expected data shapes.
"""

from __future__ import annotations

import asyncio
from pathlib import Path

import pytest

from src.config import Config, RuntimeConfig
from src.models import (
    ClassifiedJob,
    JobDetail,
    JobStub,
    RunEvent,
    SkillPortrait,
)
from src.observability import EventBus
from src.storage import Storage
from src.agent.tools import ToolContext, make_tools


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


@pytest.fixture()
def tool_ctx(
    mock_config: Config, event_bus: EventBus, storage: Storage
) -> ToolContext:
    return ToolContext(
        config=mock_config,
        event_bus=event_bus,
        storage=storage,
        run_id="test-run-001",
    )


@pytest.fixture()
def sample_stub() -> JobStub:
    return JobStub(
        source="fiveone_job",
        title="AI Engineer",
        company="TestCo",
        url="https://example.com/job/1",
        unique_hash="test_hash_1",
        location="Shanghai",
        salary="20-30K",
    )


@pytest.fixture()
def sample_detail() -> JobDetail:
    return JobDetail(
        source="fiveone_job",
        title="AI Engineer",
        company="TestCo",
        url="https://example.com/job/1",
        unique_hash="test_hash_1",
        location="Shanghai",
        salary="20-30K",
        description="Build AI models using Python and PyTorch.",
        requirements="3+ years experience with ML frameworks.",
    )


@pytest.fixture()
def sample_classified() -> ClassifiedJob:
    return ClassifiedJob(
        source="fiveone_job",
        title="AI Engineer",
        company="TestCo",
        url="https://example.com/job/1",
        unique_hash="test_hash_1",
        location="Shanghai",
        salary="20-30K",
        description="Build AI models using Python and PyTorch.",
        requirements="3+ years experience with ML frameworks.",
        is_ai_engineer=True,
        is_new_grad_or_intern=False,
        tech_tags=["Python", "PyTorch"],
        skill_portrait=SkillPortrait(
            core_skills=["Python", "PyTorch"],
            nice_to_have=["TensorFlow"],
            domain="NLP",
        ),
        reason="AI/ML focused role",
    )


# ---------------------------------------------------------------------------
# Tests: make_tools returns 6 tools
# ---------------------------------------------------------------------------


class TestMakeTools:
    def test_returns_four_tools(self, tool_ctx: ToolContext) -> None:
        tools = make_tools(tool_ctx)
        assert len(tools) == 4

    def test_tool_names(self, tool_ctx: ToolContext) -> None:
        tools = make_tools(tool_ctx)
        names = {t.__name__ for t in tools}
        assert names == {
            "search_jobs",
            "fetch_and_classify",
            "get_progress",
            "expand_query",
        }


# ---------------------------------------------------------------------------
# Tests: expand_query tool
# ---------------------------------------------------------------------------


class TestExpandQueryTool:
    async def test_returns_keywords(
        self, tool_ctx: ToolContext, collected_events: list[RunEvent]
    ) -> None:
        tools = make_tools(tool_ctx)
        expand = _get_tool(tools, "expand_query")
        result = await expand("AI Engineer 校招")
        assert isinstance(result, list)
        assert len(result) > 0

    async def test_emits_start_end_events(
        self, tool_ctx: ToolContext, collected_events: list[RunEvent]
    ) -> None:
        tools = make_tools(tool_ctx)
        expand = _get_tool(tools, "expand_query")
        await expand("AI Engineer")
        types = [e.type for e in collected_events]
        assert "tool_call_start" in types
        assert "tool_call_end" in types

    async def test_events_have_tool_name(
        self, tool_ctx: ToolContext, collected_events: list[RunEvent]
    ) -> None:
        tools = make_tools(tool_ctx)
        expand = _get_tool(tools, "expand_query")
        await expand("AI Engineer")
        start_events = [e for e in collected_events if e.type == "tool_call_start"]
        assert all(e.tool_name == "expand_query" for e in start_events)


# ---------------------------------------------------------------------------
# Tests: fetch_and_classify tool
# ---------------------------------------------------------------------------


class TestFetchAndClassifyTool:
    async def test_emits_events(
        self, tool_ctx: ToolContext, collected_events: list[RunEvent]
    ) -> None:
        tools = make_tools(tool_ctx)
        fc = _get_tool(tools, "fetch_and_classify")
        result = await fc("fiveone_job", '{"source":"fiveone_job","title":"t","company":"c","url":"http://x","unique_hash":"h"}')
        assert isinstance(result, str)
        types = [e.type for e in collected_events]
        assert "tool_call_start" in types or "error" in types


# ---------------------------------------------------------------------------
# Tests: get_progress tool
# ---------------------------------------------------------------------------


class TestGetProgressTool:
    async def test_returns_progress_dict(
        self, tool_ctx: ToolContext, collected_events: list[RunEvent]
    ) -> None:
        tools = make_tools(tool_ctx)
        progress = _get_tool(tools, "get_progress")
        result = await progress()
        assert "total_stored" in result
        assert "run_id" in result

    async def test_emits_events(
        self, tool_ctx: ToolContext, collected_events: list[RunEvent]
    ) -> None:
        tools = make_tools(tool_ctx)
        progress = _get_tool(tools, "get_progress")
        await progress()
        types = [e.type for e in collected_events]
        assert "tool_call_start" in types
        assert "tool_call_end" in types


# ---------------------------------------------------------------------------
# Tests: search_jobs tool — error path (no adapter configured for fixtures)
# ---------------------------------------------------------------------------


class TestSearchJobsTool:
    async def test_error_emitted_on_failure(
        self, tool_ctx: ToolContext, collected_events: list[RunEvent]
    ) -> None:
        """search_jobs with a bad site emits an error event instead of raising."""
        tools = make_tools(tool_ctx)
        search = _get_tool(tools, "search_jobs")
        # Call with a non-existent adapter — should not raise, should emit error
        result = await search("AI Engineer", "nonexistent_site")
        types = [e.type for e in collected_events]
        assert "error" in types

    async def test_emits_start_event(
        self, tool_ctx: ToolContext, collected_events: list[RunEvent]
    ) -> None:
        tools = make_tools(tool_ctx)
        search = _get_tool(tools, "search_jobs")
        await search("AI Engineer", "nonexistent_site")
        types = [e.type for e in collected_events]
        assert "tool_call_start" in types


# ---------------------------------------------------------------------------
# Tests: fetch_and_classify tool — error path
# ---------------------------------------------------------------------------


class TestFetchAndClassifyErrorTool:
    async def test_error_on_missing_adapter(
        self, tool_ctx: ToolContext, collected_events: list[RunEvent]
    ) -> None:
        tools = make_tools(tool_ctx)
        fc = _get_tool(tools, "fetch_and_classify")
        result = await fc("nonexistent_site", '{"source":"x","title":"t","company":"c","url":"u","unique_hash":"h"}')
        assert "error" in result
        types = [e.type for e in collected_events]
        assert "error" in types


# ---------------------------------------------------------------------------
# Tests: events carry run_id
# ---------------------------------------------------------------------------


class TestEventRunId:
    async def test_all_events_have_run_id(
        self, tool_ctx: ToolContext, collected_events: list[RunEvent]
    ) -> None:
        tools = make_tools(tool_ctx)
        progress = _get_tool(tools, "get_progress")
        await progress()
        for ev in collected_events:
            assert ev.run_id == "test-run-001"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _get_tool(tools: list, name: str):
    """Extract a tool callable by function name."""
    for t in tools:
        if t.__name__ == name:
            return t
    raise KeyError(f"Tool {name!r} not found in {[t.__name__ for t in tools]}")
