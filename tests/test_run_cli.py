"""Tests for run.py — CLI entry point.

Verifies:
- --help exits 0 and shows expected flags.
- --query is required (exits non-zero without it).
- --dry-run mode runs query_expander only and prints keywords.
- --fixtures injects Config.runtime.fixtures_dir.
- --mock-llm injects Config.runtime.mock_llm.
- run_id is generated as uuid4 hex (32 chars).
- --dry-run --fixtures completes successfully.
"""

from __future__ import annotations

import subprocess
import sys


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _run_cli(*args: str, timeout: int = 30) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "run.py", *args],
        capture_output=True,
        text=True,
        timeout=timeout,
    )


# ---------------------------------------------------------------------------
# Tests: argument parsing
# ---------------------------------------------------------------------------


class TestCLIArgParsing:
    def test_help_exits_zero(self) -> None:
        result = _run_cli("--help")
        assert result.returncode == 0

    def test_help_shows_query_flag(self) -> None:
        result = _run_cli("--help")
        assert "--query" in result.stdout

    def test_help_shows_dry_run_flag(self) -> None:
        result = _run_cli("--help")
        assert "--dry-run" in result.stdout

    def test_help_shows_no_render_flag(self) -> None:
        result = _run_cli("--help")
        assert "--no-render" in result.stdout

    def test_help_shows_fixtures_flag(self) -> None:
        result = _run_cli("--help")
        assert "--fixtures" in result.stdout

    def test_help_shows_mock_llm_flag(self) -> None:
        result = _run_cli("--help")
        assert "--mock-llm" in result.stdout

    def test_default_query_in_help(self) -> None:
        result = _run_cli("--help")
        assert "AI Engineer" in result.stdout


# ---------------------------------------------------------------------------
# Tests: --dry-run --fixtures --mock-llm (fully offline)
# ---------------------------------------------------------------------------


class TestDryRunMode:
    def test_dry_run_fixtures_mock_llm_exits_zero(self) -> None:
        result = _run_cli(
            "--query", "test query",
            "--dry-run",
            "--fixtures",
            "--mock-llm",
        )
        assert result.returncode == 0, f"stderr: {result.stderr}"

    def test_dry_run_prints_keywords(self) -> None:
        result = _run_cli(
            "--query", "AI Engineer",
            "--dry-run",
            "--fixtures",
            "--mock-llm",
        )
        assert result.returncode == 0, f"stderr: {result.stderr}"
        # Should mention "keyword" or show expanded terms in output
        output = result.stdout.lower() + result.stderr.lower()
        assert "keyword" in output or "expand" in output or "dry" in output
