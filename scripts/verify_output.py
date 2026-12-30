#!/usr/bin/env python3
"""Verify output from a run.py execution.

Usage:
    python scripts/verify_output.py [--strict]

Without --strict (default for --fixtures --mock-llm):
    - output/jobs.json exists and is valid JSON with ≥1 job
    - output/jobs.csv exists with header + data rows
    - output/report_*.html exists
    - logs/events.jsonl has run_start and done events
    - All jobs have required fields and no duplicate hashes

With --strict (for --live runs):
    - Additionally asserts ≥50 jobs and ≥2 sources
"""

from __future__ import annotations

import json
import sys
from pathlib import Path


def _fail(msg: str) -> None:
    print(f"FAIL: {msg}", file=sys.stderr)
    sys.exit(1)


def _ok(msg: str) -> None:
    print(f"  OK: {msg}")


def main() -> None:
    strict = "--strict" in sys.argv

    # --- output/jobs.json ---
    json_path = Path("output/jobs.json")
    if not json_path.exists():
        _fail("output/jobs.json not found")
    try:
        data = json.loads(json_path.read_text())
    except json.JSONDecodeError as e:
        _fail(f"output/jobs.json is invalid JSON: {e}")
    if not isinstance(data, list):
        _fail("output/jobs.json root is not a list")
    if len(data) == 0:
        _fail("output/jobs.json has 0 jobs")
    _ok(f"output/jobs.json — {len(data)} jobs")

    # --- Required fields ---
    required = {"source", "title", "company", "url", "unique_hash", "description"}
    for i, job in enumerate(data):
        missing = required - set(job.keys())
        if missing:
            _fail(f"Job [{i}] missing fields: {missing}")
    _ok("All jobs have required fields")

    # --- No duplicate hashes ---
    hashes = [j["unique_hash"] for j in data]
    if len(hashes) != len(set(hashes)):
        dupes = [h for h in hashes if hashes.count(h) > 1]
        _fail(f"Duplicate unique_hash values: {set(dupes)}")
    _ok("No duplicate hashes")

    # --- Sources ---
    sources = {j["source"] for j in data}
    _ok(f"Sources: {sources}")
    if strict and len(sources) < 2:
        _fail(f"Expected ≥2 sources in strict mode, got {len(sources)}")
    if strict and len(data) < 50:
        _fail(f"Expected ≥50 jobs in strict mode, got {len(data)}")

    # --- output/jobs.csv ---
    csv_path = Path("output/jobs.csv")
    if not csv_path.exists():
        _fail("output/jobs.csv not found")
    csv_lines = [l for l in csv_path.read_text().strip().split("\n") if l]
    if len(csv_lines) < 2:
        _fail("output/jobs.csv has no data rows")
    _ok(f"output/jobs.csv — {len(csv_lines) - 1} data rows")

    # --- HTML report ---
    reports = list(Path("output").glob("report_*.html"))
    if not reports:
        _fail("No output/report_*.html found")
    _ok(f"HTML report: {reports[0].name}")

    # --- logs/events.jsonl ---
    log_path = Path("logs/events.jsonl")
    if not log_path.exists():
        _fail("logs/events.jsonl not found")
    log_lines = [l for l in log_path.read_text().strip().split("\n") if l]
    events = []
    for line in log_lines:
        try:
            events.append(json.loads(line))
        except json.JSONDecodeError:
            _fail(f"Invalid JSON in events.jsonl: {line[:80]}")
    types = [e.get("type") for e in events]
    if "run_start" not in types:
        _fail("Missing run_start event in events.jsonl")
    if "done" not in types:
        _fail("Missing done event in events.jsonl")
    _ok(f"events.jsonl — {len(events)} events (run_start + done present)")

    print(f"\nAll checks passed! ({len(data)} jobs, {len(sources)} source(s))")


if __name__ == "__main__":
    main()
