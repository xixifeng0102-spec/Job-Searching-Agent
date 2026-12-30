"""E2E smoke tests — Task 18.

Three test tiers:
1. ``--fixtures --mock-llm`` — fully offline, <10s, $0 (default / Ralph loop).
2. ``--fixtures`` — real LLM + offline crawling (pre-commit sanity).
3. ``--live`` — real LLM + real network (pre-delivery, manual only).

Only tier 1 runs in CI / Ralph.  Tiers 2–3 are guarded by pytest marks.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _run_cli(*args: str, timeout: int = 60) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "run.py", *args],
        capture_output=True,
        text=True,
        timeout=timeout,
    )


# ---------------------------------------------------------------------------
# Tier 1: --fixtures --mock-llm (fully offline)
# ---------------------------------------------------------------------------


class TestE2EFixturesMockLLM:
    """End-to-end smoke with fixtures + mock LLM — fully offline."""

    @pytest.fixture(autouse=True)
    def _clean_state(self) -> None:
        """Remove output, logs, and database before each test for a clean slate."""
        for d in [Path("output"), Path("logs")]:
            for f in d.glob("*"):
                f.unlink(missing_ok=True)
        # Remove SQLite database to avoid duplicate hash collisions from prior runs
        db_path = Path("data/jobs.db")
        for suffix in ["", "-wal", "-shm"]:
            Path(str(db_path) + suffix).unlink(missing_ok=True)

    def test_exits_zero(self) -> None:
        result = _run_cli(
            "--query", "AI Engineer 校招",
            "--fixtures", "--mock-llm",
        )
        assert result.returncode == 0, f"stderr: {result.stderr}"

    def test_completes_under_30_seconds(self) -> None:
        """Pipeline should finish well under 30s with mock + fixtures."""
        result = _run_cli(
            "--query", "AI Engineer 校招",
            "--fixtures", "--mock-llm",
            timeout=30,
        )
        assert result.returncode == 0, f"stderr: {result.stderr}"

    def test_produces_jobs_json(self) -> None:
        result = _run_cli(
            "--query", "AI Engineer 校招",
            "--fixtures", "--mock-llm",
        )
        assert result.returncode == 0, f"stderr: {result.stderr}"
        json_path = Path("output/jobs.json")
        assert json_path.exists(), "output/jobs.json not created"
        data = json.loads(json_path.read_text())
        assert isinstance(data, list)
        assert len(data) > 0, "output/jobs.json is empty"

    def test_produces_jobs_csv(self) -> None:
        _run_cli("--query", "AI Engineer 校招", "--fixtures", "--mock-llm")
        csv_path = Path("output/jobs.csv")
        assert csv_path.exists(), "output/jobs.csv not created"
        content = csv_path.read_text()
        lines = [l for l in content.strip().split("\n") if l]
        assert len(lines) >= 2, "CSV should have header + at least 1 row"

    def test_produces_html_report(self) -> None:
        _run_cli("--query", "AI Engineer 校招", "--fixtures", "--mock-llm")
        reports = list(Path("output").glob("report_*.html"))
        assert len(reports) >= 1, "No HTML report generated"
        assert reports[0].stat().st_size > 100

    def test_produces_event_log(self) -> None:
        _run_cli("--query", "AI Engineer 校招", "--fixtures", "--mock-llm")
        log_path = Path("logs/events.jsonl")
        assert log_path.exists(), "logs/events.jsonl not created"
        lines = [l for l in log_path.read_text().strip().split("\n") if l]
        assert len(lines) > 0
        # Each line should be valid JSON
        events = [json.loads(l) for l in lines]
        types = [e["type"] for e in events]
        assert "run_start" in types, "Missing run_start event"
        assert "done" in types, "Missing done event"

    def test_jobs_have_required_fields(self) -> None:
        _run_cli("--query", "AI Engineer 校招", "--fixtures", "--mock-llm")
        data = json.loads(Path("output/jobs.json").read_text())
        required = {"source", "title", "company", "url", "unique_hash", "description"}
        for job in data:
            missing = required - set(job.keys())
            assert not missing, f"Job missing fields: {missing}"

    def test_no_duplicate_hashes(self) -> None:
        _run_cli("--query", "AI Engineer 校招", "--fixtures", "--mock-llm")
        data = json.loads(Path("output/jobs.json").read_text())
        hashes = [j["unique_hash"] for j in data]
        assert len(hashes) == len(set(hashes)), "Duplicate unique_hash values found"

    def test_jobs_from_fiveone_job_source(self) -> None:
        _run_cli("--query", "AI Engineer 校招", "--fixtures", "--mock-llm")
        data = json.loads(Path("output/jobs.json").read_text())
        sources = {j["source"] for j in data}
        assert "fiveone_job" in sources

    def test_done_event_has_payload(self) -> None:
        _run_cli("--query", "AI Engineer 校招", "--fixtures", "--mock-llm")
        log_path = Path("logs/events.jsonl")
        events = [json.loads(l) for l in log_path.read_text().strip().split("\n") if l]
        done = [e for e in events if e["type"] == "done"]
        assert len(done) == 1
        payload = done[0]["payload"]
        assert "total_jobs" in payload
        assert payload["total_jobs"] > 0
        assert "by_source" in payload
        assert "duration_seconds" in payload
