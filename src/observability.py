"""EventBus pub/sub + sinks for the Job Searching Agent.

Sinks: JsonlFileSink, RichConsoleSink, SQLiteSink (lazy init), LangfuseSink (no-op fallback).
"""

from __future__ import annotations

import asyncio
import itertools
import json
import os
import warnings
from pathlib import Path
from typing import Any, Protocol

from src.models import RunEvent


# ---------------------------------------------------------------------------
# Sink protocol
# ---------------------------------------------------------------------------


class Sink(Protocol):
    async def emit(self, event: RunEvent) -> None: ...


# ---------------------------------------------------------------------------
# EventBus
# ---------------------------------------------------------------------------


class _QueueSink:
    """Internal sink that pushes events to an asyncio.Queue."""

    def __init__(self, queue: asyncio.Queue[RunEvent]) -> None:
        self._queue = queue

    async def emit(self, event: RunEvent) -> None:
        await self._queue.put(event)


class EventBus:
    """Publish-subscribe bus for RunEvent distribution.

    Uses ``itertools.count()`` for monotonic seq assignment (GIL-safe).
    """

    def __init__(self) -> None:
        self._sinks: list[Sink] = []
        self._seq = itertools.count()

    def subscribe(self, sink: Sink) -> None:
        self._sinks.append(sink)

    def subscribe_as_queue(self) -> asyncio.Queue[RunEvent]:
        """Create and subscribe a queue sink, returning the queue for consumption."""
        queue: asyncio.Queue[RunEvent] = asyncio.Queue()
        self.subscribe(_QueueSink(queue))
        return queue

    async def emit(self, type_: str, *, run_id: str = "", payload: Any | None = None, **kw: Any) -> RunEvent:
        seq = next(self._seq)
        event = RunEvent(type=type_, run_id=run_id, seq=seq, payload=payload, **kw)
        for sink in self._sinks:
            await sink.emit(event)
        return event


# ---------------------------------------------------------------------------
# JsonlFileSink
# ---------------------------------------------------------------------------


class JsonlFileSink:
    """Append events as JSON lines to a log file."""

    def __init__(self, log_dir: str = "logs") -> None:
        self._log_dir = Path(log_dir)

    async def emit(self, event: RunEvent) -> None:
        self._log_dir.mkdir(parents=True, exist_ok=True)
        path = self._log_dir / "events.jsonl"
        line = event.model_dump_json() + "\n"
        with open(path, "a") as f:
            f.write(line)


# ---------------------------------------------------------------------------
# RichConsoleSink
# ---------------------------------------------------------------------------


class RichConsoleSink:
    """Print events to console via Rich."""

    async def emit(self, event: RunEvent) -> None:
        from rich.console import Console

        console = Console(stderr=True)
        style = _STYLE_MAP.get(event.type, "dim")
        console.print(f"[{style}][{event.type}][/{style}] seq={event.seq} {event.payload or ''}")


_STYLE_MAP: dict[str, str] = {
    "tool_call_start": "cyan",
    "tool_call_end": "green",
    "error": "bold red",
    "done": "bold green",
    "budget_warning": "bold yellow",
    "early_abort": "bold yellow",
    "info": "blue",
}


# ---------------------------------------------------------------------------
# SQLiteSink (lazy init)
# ---------------------------------------------------------------------------


class SQLiteSink:
    """Persist events to SQLite. Uses a single persistent connection serialized
    by an asyncio.Lock so concurrent emits from multiple tools don't race for
    write locks (WAL allows only one writer at a time).
    """

    def __init__(self, db_path: str = "data/events.db") -> None:
        self._db_path = db_path
        self._db: Any = None
        self._lock = asyncio.Lock()

    async def _ensure_connection(self) -> None:
        if self._db is not None:
            return
        import aiosqlite

        Path(self._db_path).parent.mkdir(parents=True, exist_ok=True)
        self._db = await aiosqlite.connect(self._db_path)
        await self._db.execute("PRAGMA journal_mode=WAL;")
        await self._db.execute("PRAGMA busy_timeout=10000;")
        await self._db.execute("""
            CREATE TABLE IF NOT EXISTS events (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                type TEXT NOT NULL,
                run_id TEXT NOT NULL,
                seq INTEGER NOT NULL,
                timestamp TEXT NOT NULL,
                payload TEXT,
                tool_name TEXT
            )
        """)
        await self._db.commit()

    async def emit(self, event: RunEvent) -> None:
        async with self._lock:
            await self._ensure_connection()
            payload_json = json.dumps(event.payload) if event.payload is not None else None
            await self._db.execute(
                "INSERT INTO events (type, run_id, seq, timestamp, payload, tool_name) "
                "VALUES (?, ?, ?, ?, ?, ?)",
                (
                    event.type,
                    event.run_id,
                    event.seq,
                    event.timestamp.isoformat(),
                    payload_json,
                    event.tool_name,
                ),
            )
            await self._db.commit()


# ---------------------------------------------------------------------------
# LangfuseSink (no-op when env vars missing)
# ---------------------------------------------------------------------------


class LangfuseSink:
    """Forward events to Langfuse.  Falls back to no-op when env vars are missing."""

    def __init__(self) -> None:
        self.enabled = bool(
            os.environ.get("LANGFUSE_PUBLIC_KEY")
            and os.environ.get("LANGFUSE_SECRET_KEY")
        )
        if not self.enabled:
            warnings.warn(
                "Langfuse env vars (LANGFUSE_PUBLIC_KEY / LANGFUSE_SECRET_KEY) not set — "
                "LangfuseSink disabled.",
                stacklevel=2,
            )

    async def emit(self, event: RunEvent) -> None:
        if not self.enabled:
            return
        # Real Langfuse integration deferred to when it's actually needed
        # (trace/span creation will go here)


# ---------------------------------------------------------------------------
# render_report stub
# ---------------------------------------------------------------------------


def render_report(
    run_id: str,
    *,
    db_path: str = "data/events.db",
    output_dir: str = "output",
) -> str | None:
    """Render an HTML report for the given run_id.

    Reads events from the SQLite events table, filters by run_id,
    and produces an HTML report via Jinja2.

    Returns the path to the generated file, or None if no events found.
    """
    import sqlite3

    import jinja2

    db = Path(db_path)
    if not db.exists():
        return None

    conn = sqlite3.connect(str(db))
    conn.row_factory = sqlite3.Row
    try:
        rows = conn.execute(
            "SELECT type, run_id, seq, timestamp, payload, tool_name "
            "FROM events WHERE run_id = ? ORDER BY seq",
            (run_id,),
        ).fetchall()
    except sqlite3.OperationalError:
        conn.close()
        return None

    if not rows:
        conn.close()
        return None

    conn.close()

    # Parse events for template context
    events: list[dict[str, Any]] = []
    errors: list[dict[str, str]] = []
    done_payload: dict[str, Any] | None = None
    keywords: list[str] = []

    for row in rows:
        payload_raw = row["payload"]
        payload_data: Any = None
        if payload_raw:
            try:
                payload_data = json.loads(payload_raw)
            except (json.JSONDecodeError, TypeError):
                payload_data = payload_raw

        # Build a short summary for the timeline
        payload_summary = ""
        if isinstance(payload_data, dict):
            # Pick a few keys for display
            parts = []
            for k, v in list(payload_data.items())[:3]:
                parts.append(f"{k}={v}")
            payload_summary = ", ".join(parts)
        elif payload_data is not None:
            payload_summary = str(payload_data)[:120]

        events.append({
            "type": row["type"],
            "seq": row["seq"],
            "timestamp": row["timestamp"],
            "tool_name": row["tool_name"],
            "payload_summary": payload_summary,
        })

        # Collect errors
        if row["type"] == "error" and isinstance(payload_data, dict):
            errors.append({
                "site": payload_data.get("site", "unknown"),
                "message": payload_data.get("message", str(payload_data)),
            })

        # Extract done payload for summary
        if row["type"] == "done" and isinstance(payload_data, dict):
            done_payload = payload_data

        # Extract keyword expansions
        if row["tool_name"] == "expand_query" and row["type"] == "tool_call_end":
            if isinstance(payload_data, dict) and "keywords" in payload_data:
                keywords.extend(payload_data["keywords"])

    # Build summary from done payload
    total_jobs = done_payload.get("total_jobs", 0) if done_payload else 0
    by_source: dict[str, int] = done_payload.get("by_source", {}) if done_payload else {}
    duration_seconds: float = done_payload.get("duration_seconds", 0.0) if done_payload else 0.0
    if done_payload and not keywords:
        keywords = done_payload.get("keywords_used", [])

    # Dedupe keywords while preserving order
    seen: set[str] = set()
    unique_keywords: list[str] = []
    for kw in keywords:
        if kw not in seen:
            seen.add(kw)
            unique_keywords.append(kw)

    # Render template
    template_path = Path(__file__).parent / "report_template.html"
    env = jinja2.Environment(
        loader=jinja2.FileSystemLoader(str(template_path.parent)),
        autoescape=True,
    )
    template = env.get_template("report_template.html")

    import datetime as _dt

    html = template.render(
        run_id=run_id,
        generated_at=_dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
        total_jobs=total_jobs,
        duration_seconds=duration_seconds,
        by_source=by_source,
        events=events,
        errors=errors,
        keywords=unique_keywords,
    )

    # Write output
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"report_{run_id}.html"
    out_path.write_text(html, encoding="utf-8")
    return str(out_path)
