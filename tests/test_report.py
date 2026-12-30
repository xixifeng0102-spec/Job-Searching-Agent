"""Tests for report rendering — src/observability.render_report + report_template.html.

Verifies:
- render_report produces valid HTML with run_id, summary stats, tool timeline,
  errors by site, and keyword expansion history.
- render_report returns None for a run_id with no events.
- Output is written to output/report_{run_id}.html.
"""

from __future__ import annotations

import json
from pathlib import Path

import aiosqlite
import pytest

from src.observability import render_report


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


async def _seed_db(db_path: str, run_id: str) -> None:
    """Seed an events table with representative data for testing."""
    async with aiosqlite.connect(db_path) as db:
        await db.execute("PRAGMA journal_mode=WAL;")
        await db.execute("""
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
        events = [
            ("run_start", run_id, 0, "2026-04-13T10:00:00+00:00", None, None),
            (
                "tool_call_start", run_id, 1, "2026-04-13T10:00:01+00:00",
                json.dumps({"site": "fiveone_job", "keyword": "AI Engineer"}),
                "search_jobs",
            ),
            (
                "tool_call_end", run_id, 2, "2026-04-13T10:00:03+00:00",
                json.dumps({"jobs_found": 12}),
                "search_jobs",
            ),
            (
                "tool_call_start", run_id, 3, "2026-04-13T10:00:04+00:00",
                json.dumps({"site": "lagou", "keyword": "机器学习"}),
                "search_jobs",
            ),
            (
                "error", run_id, 4, "2026-04-13T10:00:05+00:00",
                json.dumps({"site": "lagou", "message": "Connection timeout"}),
                "search_jobs",
            ),
            (
                "tool_call_start", run_id, 5, "2026-04-13T10:00:06+00:00",
                json.dumps({"url": "https://example.com/job/1"}),
                "fetch_detail",
            ),
            (
                "tool_call_end", run_id, 6, "2026-04-13T10:00:07+00:00",
                json.dumps({"ok": True}),
                "fetch_detail",
            ),
            (
                "tool_call_start", run_id, 7, "2026-04-13T10:00:08+00:00",
                json.dumps({"query": "AI Engineer 校招"}),
                "expand_query",
            ),
            (
                "tool_call_end", run_id, 8, "2026-04-13T10:00:09+00:00",
                json.dumps({"keywords": ["AI Engineer", "机器学习工程师", "深度学习", "NLP", "算法工程师"]}),
                "expand_query",
            ),
            (
                "done", run_id, 9, "2026-04-13T10:00:10+00:00",
                json.dumps({
                    "run_id": run_id,
                    "total_jobs": 25,
                    "by_source": {"fiveone_job": 15, "lagou": 10},
                    "keywords_used": ["AI Engineer", "机器学习工程师", "深度学习"],
                    "duration_seconds": 10.0,
                    "jobs": [],
                }),
                None,
            ),
        ]
        # Also add an event for a DIFFERENT run_id to test filtering
        events.append(
            ("run_start", "other-run", 0, "2026-04-13T09:00:00+00:00", None, None),
        )
        for ev in events:
            await db.execute(
                "INSERT INTO events (type, run_id, seq, timestamp, payload, tool_name) "
                "VALUES (?, ?, ?, ?, ?, ?)",
                ev,
            )
        await db.commit()


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


@pytest.fixture()
def db_path(tmp_path: Path) -> str:
    return str(tmp_path / "test.db")


@pytest.mark.asyncio
async def test_render_report_produces_html(db_path: str, tmp_path: Path) -> None:
    """render_report should produce an HTML file with key sections."""
    run_id = "test-run-001"
    await _seed_db(db_path, run_id)

    output_dir = str(tmp_path / "output")
    result = render_report(run_id, db_path=db_path, output_dir=output_dir)

    assert result is not None
    assert Path(result).exists()
    html = Path(result).read_text(encoding="utf-8")

    # Summary section
    assert run_id in html
    assert "25" in html  # total_jobs
    assert "fiveone_job" in html
    assert "lagou" in html

    # Tool timeline
    assert "search_jobs" in html
    assert "fetch_detail" in html
    assert "expand_query" in html

    # Errors by site
    assert "Connection timeout" in html

    # Keyword expansion
    assert "AI Engineer" in html
    assert "机器学习工程师" in html


@pytest.mark.asyncio
async def test_render_report_returns_none_for_empty_run(db_path: str, tmp_path: Path) -> None:
    """render_report returns None when no events exist for the run_id."""
    # Create schema but no events for this run_id
    await _seed_db(db_path, "some-other-run")

    result = render_report("nonexistent-run", db_path=db_path, output_dir=str(tmp_path / "output"))
    assert result is None


@pytest.mark.asyncio
async def test_render_report_filters_by_run_id(db_path: str, tmp_path: Path) -> None:
    """Report should only contain events for the specified run_id."""
    run_id = "test-run-001"
    await _seed_db(db_path, run_id)

    result = render_report(run_id, db_path=db_path, output_dir=str(tmp_path / "output"))
    assert result is not None
    html = Path(result).read_text(encoding="utf-8")

    # Should NOT contain the other run's data
    assert "other-run" not in html


@pytest.mark.asyncio
async def test_render_report_output_path(db_path: str, tmp_path: Path) -> None:
    """Report file should be named report_{run_id}.html in the output dir."""
    run_id = "test-run-002"
    await _seed_db(db_path, run_id)

    output_dir = str(tmp_path / "output")
    result = render_report(run_id, db_path=db_path, output_dir=output_dir)

    assert result is not None
    expected = tmp_path / "output" / f"report_{run_id}.html"
    assert Path(result) == expected


@pytest.mark.asyncio
async def test_render_report_valid_html_structure(db_path: str, tmp_path: Path) -> None:
    """Report should have basic HTML structure."""
    run_id = "test-run-003"
    await _seed_db(db_path, run_id)

    result = render_report(run_id, db_path=db_path, output_dir=str(tmp_path / "output"))
    assert result is not None
    html = Path(result).read_text(encoding="utf-8")

    assert "<!DOCTYPE html>" in html or "<html" in html
    assert "</html>" in html
    assert "<body" in html
    assert "</body>" in html
