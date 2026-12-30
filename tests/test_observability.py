"""Tests for src/observability.py — EventBus + sinks."""

from __future__ import annotations

import asyncio
import json
import os
import tempfile
from pathlib import Path
from unittest.mock import patch

import pytest

from src.models import RunEvent
from src.observability import (
    EventBus,
    JsonlFileSink,
    LangfuseSink,
    RichConsoleSink,
    SQLiteSink,
    render_report,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_event(run_id: str = "test-run", type_: str = "info", seq: int = 0, **kw) -> RunEvent:
    return RunEvent(type=type_, run_id=run_id, seq=seq, **kw)


class _CollectorSink:
    """Test sink that collects events."""

    def __init__(self) -> None:
        self.events: list[RunEvent] = []

    async def emit(self, event: RunEvent) -> None:
        self.events.append(event)


# ---------------------------------------------------------------------------
# EventBus basics
# ---------------------------------------------------------------------------


class TestEventBus:
    async def test_subscribe_and_emit_broadcasts(self):
        bus = EventBus()
        sink_a = _CollectorSink()
        sink_b = _CollectorSink()
        bus.subscribe(sink_a)
        bus.subscribe(sink_b)

        await bus.emit("info", run_id="r1", payload={"msg": "hello"})

        assert len(sink_a.events) == 1
        assert len(sink_b.events) == 1
        assert sink_a.events[0].type == "info"
        assert sink_a.events[0].run_id == "r1"
        assert sink_a.events[0].payload == {"msg": "hello"}

    async def test_emit_auto_assigns_seq(self):
        bus = EventBus()
        sink = _CollectorSink()
        bus.subscribe(sink)

        await bus.emit("a", run_id="r1")
        await bus.emit("b", run_id="r1")
        await bus.emit("c", run_id="r1")

        seqs = [e.seq for e in sink.events]
        assert seqs == [0, 1, 2]

    async def test_concurrent_emit_seq_strictly_monotonic(self):
        """Concurrent emit calls must produce strictly increasing seq values."""
        bus = EventBus()
        sink = _CollectorSink()
        bus.subscribe(sink)

        # Fire many emits concurrently
        tasks = [bus.emit("evt", run_id="r1") for _ in range(100)]
        await asyncio.gather(*tasks)

        seqs = [e.seq for e in sink.events]
        assert len(seqs) == 100
        # All unique
        assert len(set(seqs)) == 100
        # Monotonic increasing (each seq > previous)
        for i in range(1, len(seqs)):
            assert seqs[i] > seqs[i - 1], f"seq[{i}]={seqs[i]} not > seq[{i-1}]={seqs[i-1]}"

    async def test_subscribe_dynamic_after_emit(self):
        """Sinks added after some emits only receive subsequent events."""
        bus = EventBus()
        sink_early = _CollectorSink()
        bus.subscribe(sink_early)

        await bus.emit("first", run_id="r1")

        sink_late = _CollectorSink()
        bus.subscribe(sink_late)

        await bus.emit("second", run_id="r1")

        assert len(sink_early.events) == 2
        assert len(sink_late.events) == 1
        assert sink_late.events[0].type == "second"


class TestSubscribeAsQueue:
    async def test_queue_receives_events(self):
        bus = EventBus()
        queue = bus.subscribe_as_queue()

        await bus.emit("a", run_id="r1")
        await bus.emit("b", run_id="r1")

        events = []
        while not queue.empty():
            events.append(await queue.get())

        assert len(events) == 2
        assert events[0].type == "a"
        assert events[1].type == "b"

    async def test_queue_can_be_consumed_with_async_for(self):
        """subscribe_as_queue returns a queue that works with async consumption."""
        bus = EventBus()
        queue = bus.subscribe_as_queue()

        await bus.emit("x", run_id="r1")
        await bus.emit("done", run_id="r1")

        collected = []
        # Drain queue
        while not queue.empty():
            ev = await queue.get()
            collected.append(ev)

        assert len(collected) == 2
        assert collected[0].type == "x"
        assert collected[1].type == "done"


# ---------------------------------------------------------------------------
# JsonlFileSink
# ---------------------------------------------------------------------------


class TestJsonlFileSink:
    async def test_writes_jsonl(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            sink = JsonlFileSink(log_dir=tmpdir)
            event = _make_event(run_id="r1", type_="tool_call_start", payload={"tool": "search"})
            await sink.emit(event)

            log_file = Path(tmpdir) / "events.jsonl"
            assert log_file.exists()

            line = log_file.read_text().strip()
            data = json.loads(line)
            assert data["type"] == "tool_call_start"
            assert data["run_id"] == "r1"


# ---------------------------------------------------------------------------
# RichConsoleSink
# ---------------------------------------------------------------------------


class TestRichConsoleSink:
    async def test_emit_does_not_raise(self):
        """RichConsoleSink should emit without errors."""
        sink = RichConsoleSink()
        event = _make_event(type_="info", payload={"msg": "hi"})
        # Should not raise
        await sink.emit(event)


# ---------------------------------------------------------------------------
# SQLiteSink — lazy init
# ---------------------------------------------------------------------------


class TestSQLiteSink:
    async def test_lazy_init_creates_db_on_first_emit(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = Path(tmpdir) / "test.db"
            sink = SQLiteSink(db_path=str(db_path))

            # DB should not exist yet (lazy)
            assert not db_path.exists()

            event = _make_event(run_id="r1", type_="tool_call_start")
            await sink.emit(event)

            # Now it should exist
            assert db_path.exists()

    async def test_stores_events(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = Path(tmpdir) / "test.db"
            sink = SQLiteSink(db_path=str(db_path))

            await sink.emit(_make_event(run_id="r1", type_="a"))
            await sink.emit(_make_event(run_id="r1", type_="b"))

            import aiosqlite

            async with aiosqlite.connect(str(db_path)) as db:
                cursor = await db.execute("SELECT type FROM events ORDER BY seq")
                rows = await cursor.fetchall()

            assert [r[0] for r in rows] == ["a", "b"]


# ---------------------------------------------------------------------------
# LangfuseSink — env-var fallback
# ---------------------------------------------------------------------------


class TestLangfuseSink:
    async def test_noop_when_env_vars_missing(self):
        """When Langfuse env vars are absent, emit should be a no-op (no error)."""
        env = {k: v for k, v in os.environ.items()
               if k not in ("LANGFUSE_PUBLIC_KEY", "LANGFUSE_SECRET_KEY", "LANGFUSE_HOST")}
        with patch.dict(os.environ, env, clear=True):
            sink = LangfuseSink()
            event = _make_event(type_="info")
            # Must not raise
            await sink.emit(event)

    async def test_enabled_flag(self):
        """LangfuseSink can report whether it's active."""
        env = {k: v for k, v in os.environ.items()
               if k not in ("LANGFUSE_PUBLIC_KEY", "LANGFUSE_SECRET_KEY", "LANGFUSE_HOST")}
        with patch.dict(os.environ, env, clear=True):
            sink = LangfuseSink()
            assert sink.enabled is False


# ---------------------------------------------------------------------------
# render_report stub
# ---------------------------------------------------------------------------


class TestRenderReport:
    def test_render_report_stub(self):
        """render_report should exist and be callable (stub for now)."""
        result = render_report("some-run-id")
        assert result is None or isinstance(result, str)
