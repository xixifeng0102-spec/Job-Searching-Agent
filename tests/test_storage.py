"""Tests for src/storage.py — SQLite WAL storage layer."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

import aiosqlite
import pytest

from src.models import ClassifiedJob, SkillPortrait
from src.storage import Storage


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_classified_job(
    unique_hash: str = "hash1",
    source: str = "fiveone_job",
    title: str = "AI Engineer",
    company: str = "Acme",
    url: str = "https://example.com/job/1",
    tech_tags: list[str] | None = None,
) -> ClassifiedJob:
    return ClassifiedJob(
        source=source,
        title=title,
        company=company,
        url=url,
        unique_hash=unique_hash,
        description="Build ML models",
        is_ai_engineer=True,
        is_new_grad_or_intern=True,
        tech_tags=tech_tags or ["python", "pytorch"],
        skill_portrait=SkillPortrait(core_skills=["python", "ml"]),
        reason="Matches AI engineer criteria",
    )


# ---------------------------------------------------------------------------
# Schema & WAL mode
# ---------------------------------------------------------------------------


class TestSchemaAndWAL:
    async def test_wal_mode_enabled(self, tmp_path: Path):
        db_path = tmp_path / "test.db"
        storage = Storage(db_path=str(db_path))
        await storage.initialize()

        async with aiosqlite.connect(str(db_path)) as db:
            cursor = await db.execute("PRAGMA journal_mode;")
            row = await cursor.fetchone()
            assert row[0] == "wal"

        await storage.close()

    async def test_creates_jobs_table_with_run_id(self, tmp_path: Path):
        db_path = tmp_path / "test.db"
        storage = Storage(db_path=str(db_path))
        await storage.initialize()

        async with aiosqlite.connect(str(db_path)) as db:
            cursor = await db.execute("PRAGMA table_info(jobs);")
            cols = {row[1] for row in await cursor.fetchall()}
            assert "run_id" in cols
            assert "run_status" in cols
            assert "unique_hash" in cols

        await storage.close()

    async def test_creates_tool_calls_table(self, tmp_path: Path):
        db_path = tmp_path / "test.db"
        storage = Storage(db_path=str(db_path))
        await storage.initialize()

        async with aiosqlite.connect(str(db_path)) as db:
            cursor = await db.execute("PRAGMA table_info(tool_calls);")
            cols = {row[1] for row in await cursor.fetchall()}
            assert "run_id" in cols
            assert "tool_name" in cols

        await storage.close()

    async def test_creates_keywords_used_table(self, tmp_path: Path):
        db_path = tmp_path / "test.db"
        storage = Storage(db_path=str(db_path))
        await storage.initialize()

        async with aiosqlite.connect(str(db_path)) as db:
            cursor = await db.execute("PRAGMA table_info(keywords_used);")
            cols = {row[1] for row in await cursor.fetchall()}
            assert "run_id" in cols
            assert "keyword" in cols

        await storage.close()

    async def test_run_status_check_constraint(self, tmp_path: Path):
        """run_status only allows running/completed/failed."""
        db_path = tmp_path / "test.db"
        storage = Storage(db_path=str(db_path))
        await storage.initialize()

        async with aiosqlite.connect(str(db_path)) as db:
            with pytest.raises(aiosqlite.IntegrityError):
                await db.execute(
                    "INSERT INTO jobs (run_id, run_status, unique_hash, source, title, "
                    "company, url, description, is_ai_engineer, is_new_grad_or_intern, "
                    "tech_tags, skill_portrait, reason) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    ("r1", "invalid_status", "h1", "src", "t", "c", "u", "d", 1, 1, "", "{}", "r"),
                )
                await db.commit()

        await storage.close()


# ---------------------------------------------------------------------------
# run_id filtering
# ---------------------------------------------------------------------------


class TestRunIdFiltering:
    async def test_query_jobs_by_run_id(self, tmp_path: Path):
        db_path = tmp_path / "test.db"
        storage = Storage(db_path=str(db_path))
        await storage.initialize()

        job1 = _make_classified_job(unique_hash="h1")
        job2 = _make_classified_job(unique_hash="h2")
        job3 = _make_classified_job(unique_hash="h3")

        await storage.store_job(job1, run_id="run-a")
        await storage.store_job(job2, run_id="run-a")
        await storage.store_job(job3, run_id="run-b")

        jobs_a = await storage.get_jobs(run_id="run-a")
        jobs_b = await storage.get_jobs(run_id="run-b")

        assert len(jobs_a) == 2
        assert len(jobs_b) == 1
        assert jobs_b[0].unique_hash == "h3"

        await storage.close()


# ---------------------------------------------------------------------------
# Orphan recovery
# ---------------------------------------------------------------------------


class TestOrphanRecovery:
    async def test_fix_orphan_running_to_failed(self, tmp_path: Path):
        db_path = tmp_path / "test.db"
        storage = Storage(db_path=str(db_path))
        await storage.initialize()

        # Simulate a crashed run that left status='running'
        job = _make_classified_job(unique_hash="orphan1")
        await storage.store_job(job, run_id="crashed-run", status="running")

        # Fix orphans
        fixed_count = await storage.fix_orphan_runs()
        assert fixed_count >= 1

        # Verify status changed to 'failed'
        async with aiosqlite.connect(str(db_path)) as db:
            cursor = await db.execute(
                "SELECT run_status FROM jobs WHERE run_id = ?", ("crashed-run",)
            )
            row = await cursor.fetchone()
            assert row[0] == "failed"

        await storage.close()

    async def test_fix_orphans_does_not_touch_completed(self, tmp_path: Path):
        db_path = tmp_path / "test.db"
        storage = Storage(db_path=str(db_path))
        await storage.initialize()

        job = _make_classified_job(unique_hash="ok1")
        await storage.store_job(job, run_id="good-run", status="completed")

        await storage.fix_orphan_runs()

        async with aiosqlite.connect(str(db_path)) as db:
            cursor = await db.execute(
                "SELECT run_status FROM jobs WHERE run_id = ?", ("good-run",)
            )
            row = await cursor.fetchone()
            assert row[0] == "completed"

        await storage.close()


# ---------------------------------------------------------------------------
# Dedupe by unique_hash
# ---------------------------------------------------------------------------


class TestDedupe:
    async def test_duplicate_unique_hash_is_skipped(self, tmp_path: Path):
        db_path = tmp_path / "test.db"
        storage = Storage(db_path=str(db_path))
        await storage.initialize()

        job = _make_classified_job(unique_hash="dup1")
        inserted_1 = await storage.store_job(job, run_id="r1")
        inserted_2 = await storage.store_job(job, run_id="r1")

        assert inserted_1 is True
        assert inserted_2 is False

        jobs = await storage.get_jobs(run_id="r1")
        assert len(jobs) == 1

        await storage.close()


# ---------------------------------------------------------------------------
# JSON / CSV export
# ---------------------------------------------------------------------------


class TestExport:
    async def test_export_json(self, tmp_path: Path):
        db_path = tmp_path / "test.db"
        storage = Storage(db_path=str(db_path))
        await storage.initialize()

        job = _make_classified_job(unique_hash="exp1", tech_tags=["python", "pytorch"])
        await storage.store_job(job, run_id="r1")

        out_path = tmp_path / "jobs.json"
        await storage.export_json(run_id="r1", path=out_path)

        data = json.loads(out_path.read_text())
        assert len(data) == 1
        assert data[0]["unique_hash"] == "exp1"
        assert data[0]["tech_tags"] == ["python", "pytorch"]

        await storage.close()

    async def test_export_csv(self, tmp_path: Path):
        db_path = tmp_path / "test.db"
        storage = Storage(db_path=str(db_path))
        await storage.initialize()

        job = _make_classified_job(unique_hash="exp2", tech_tags=["python", "tensorflow"])
        await storage.store_job(job, run_id="r1")

        out_path = tmp_path / "jobs.csv"
        await storage.export_csv(run_id="r1", path=out_path)

        content = out_path.read_text()
        lines = content.strip().split("\n")
        assert len(lines) == 2  # header + 1 row
        # tech_tags should use | separator in CSV
        assert "python|tensorflow" in lines[1]

        await storage.close()


# ---------------------------------------------------------------------------
# Tool calls & keywords logging
# ---------------------------------------------------------------------------


class TestToolCallsAndKeywords:
    async def test_log_tool_call(self, tmp_path: Path):
        db_path = tmp_path / "test.db"
        storage = Storage(db_path=str(db_path))
        await storage.initialize()

        await storage.log_tool_call(
            run_id="r1",
            tool_name="search_jobs",
            input_data={"query": "AI"},
            output_data={"count": 10},
        )

        async with aiosqlite.connect(str(db_path)) as db:
            cursor = await db.execute("SELECT tool_name FROM tool_calls WHERE run_id = ?", ("r1",))
            row = await cursor.fetchone()
            assert row[0] == "search_jobs"

        await storage.close()

    async def test_log_keywords(self, tmp_path: Path):
        db_path = tmp_path / "test.db"
        storage = Storage(db_path=str(db_path))
        await storage.initialize()

        await storage.log_keywords(run_id="r1", keywords=["AI", "ML", "深度学习"])

        async with aiosqlite.connect(str(db_path)) as db:
            cursor = await db.execute(
                "SELECT keyword FROM keywords_used WHERE run_id = ? ORDER BY keyword",
                ("r1",),
            )
            rows = await cursor.fetchall()
            keywords = [r[0] for r in rows]
            assert keywords == ["AI", "ML", "深度学习"]

        await storage.close()


# ---------------------------------------------------------------------------
# Update run status
# ---------------------------------------------------------------------------


class TestRunStatus:
    async def test_update_run_status(self, tmp_path: Path):
        db_path = tmp_path / "test.db"
        storage = Storage(db_path=str(db_path))
        await storage.initialize()

        job = _make_classified_job(unique_hash="s1")
        await storage.store_job(job, run_id="r1", status="running")

        await storage.update_run_status(run_id="r1", status="completed")

        async with aiosqlite.connect(str(db_path)) as db:
            cursor = await db.execute(
                "SELECT run_status FROM jobs WHERE run_id = ?", ("r1",)
            )
            row = await cursor.fetchone()
            assert row[0] == "completed"

        await storage.close()
