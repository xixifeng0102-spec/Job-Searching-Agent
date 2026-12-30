"""SQLite WAL storage layer — jobs, tool_calls, keywords_used.

All tables include run_id for partitioning. Jobs table has run_status
with CHECK constraint. Supports orphan recovery, dedupe, JSON/CSV export.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import aiosqlite

from src.models import ClassifiedJob, SkillPortrait


class Storage:
    """Async SQLite storage with WAL mode, run_id partitioning, and dedupe."""

    def __init__(self, db_path: str = "data/jobs.db") -> None:
        self._db_path = db_path
        self._db: aiosqlite.Connection | None = None

    async def initialize(self) -> None:
        """Create schema with WAL mode and busy timeout."""
        Path(self._db_path).parent.mkdir(parents=True, exist_ok=True)
        self._db = await aiosqlite.connect(self._db_path)
        await self._db.execute("PRAGMA journal_mode=WAL;")
        await self._db.execute("PRAGMA busy_timeout=5000;")
        await self._create_schema()

    async def _create_schema(self) -> None:
        assert self._db is not None
        await self._db.execute("""
            CREATE TABLE IF NOT EXISTS jobs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                run_id TEXT NOT NULL,
                run_status TEXT NOT NULL DEFAULT 'running'
                    CHECK (run_status IN ('running', 'completed', 'failed')),
                unique_hash TEXT NOT NULL UNIQUE,
                source TEXT NOT NULL,
                title TEXT NOT NULL,
                company TEXT NOT NULL,
                url TEXT NOT NULL,
                location TEXT,
                salary TEXT,
                description TEXT NOT NULL,
                requirements TEXT,
                is_ai_engineer INTEGER NOT NULL,
                is_new_grad_or_intern INTEGER NOT NULL,
                tech_tags TEXT NOT NULL,
                skill_portrait TEXT NOT NULL,
                reason TEXT NOT NULL
            )
        """)
        await self._db.execute("""
            CREATE TABLE IF NOT EXISTS tool_calls (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                run_id TEXT NOT NULL,
                tool_name TEXT NOT NULL,
                input_data TEXT,
                output_data TEXT,
                timestamp TEXT NOT NULL DEFAULT (datetime('now'))
            )
        """)
        await self._db.execute("""
            CREATE TABLE IF NOT EXISTS keywords_used (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                run_id TEXT NOT NULL,
                keyword TEXT NOT NULL
            )
        """)
        await self._db.commit()

    async def close(self) -> None:
        if self._db:
            await self._db.close()
            self._db = None

    # -------------------------------------------------------------------
    # Job storage
    # -------------------------------------------------------------------

    async def store_job(
        self,
        job: ClassifiedJob,
        *,
        run_id: str,
        status: str = "running",
    ) -> bool:
        """Insert a job. Returns True if inserted, False if dedupe skipped."""
        assert self._db is not None
        tech_tags_str = "|".join(job.tech_tags)
        portrait_json = job.skill_portrait.model_dump_json()
        try:
            await self._db.execute(
                "INSERT INTO jobs "
                "(run_id, run_status, unique_hash, source, title, company, url, "
                "location, salary, description, requirements, is_ai_engineer, "
                "is_new_grad_or_intern, tech_tags, skill_portrait, reason) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    run_id,
                    status,
                    job.unique_hash,
                    job.source,
                    job.title,
                    job.company,
                    job.url,
                    job.location,
                    job.salary,
                    job.description,
                    job.requirements,
                    int(job.is_ai_engineer),
                    int(job.is_new_grad_or_intern),
                    tech_tags_str,
                    portrait_json,
                    job.reason,
                ),
            )
            await self._db.commit()
            return True
        except aiosqlite.IntegrityError:
            # Duplicate unique_hash — skip
            return False

    async def get_jobs(self, *, run_id: str) -> list[ClassifiedJob]:
        """Retrieve all jobs for a given run_id."""
        assert self._db is not None
        cursor = await self._db.execute(
            "SELECT source, title, company, url, unique_hash, location, salary, "
            "description, requirements, is_ai_engineer, is_new_grad_or_intern, "
            "tech_tags, skill_portrait, reason "
            "FROM jobs WHERE run_id = ?",
            (run_id,),
        )
        rows = await cursor.fetchall()
        results: list[ClassifiedJob] = []
        for row in rows:
            (
                source, title, company, url, unique_hash, location, salary,
                description, requirements, is_ai_engineer, is_new_grad_or_intern,
                tech_tags_str, portrait_json, reason,
            ) = row
            results.append(
                ClassifiedJob(
                    source=source,
                    title=title,
                    company=company,
                    url=url,
                    unique_hash=unique_hash,
                    location=location,
                    salary=salary,
                    description=description,
                    requirements=requirements,
                    is_ai_engineer=bool(is_ai_engineer),
                    is_new_grad_or_intern=bool(is_new_grad_or_intern),
                    tech_tags=tech_tags_str.split("|") if tech_tags_str else [],
                    skill_portrait=SkillPortrait.model_validate_json(portrait_json),
                    reason=reason,
                )
            )
        return results

    # -------------------------------------------------------------------
    # Run status management
    # -------------------------------------------------------------------

    async def update_run_status(self, *, run_id: str, status: str) -> None:
        """Update run_status for all jobs in a run."""
        assert self._db is not None
        await self._db.execute(
            "UPDATE jobs SET run_status = ? WHERE run_id = ?",
            (status, run_id),
        )
        await self._db.commit()

    async def fix_orphan_runs(self) -> int:
        """Fix crashed runs: set status from 'running' to 'failed'. Returns count."""
        assert self._db is not None
        cursor = await self._db.execute(
            "UPDATE jobs SET run_status = 'failed' WHERE run_status = 'running'"
        )
        await self._db.commit()
        return cursor.rowcount

    # -------------------------------------------------------------------
    # Tool calls & keywords logging
    # -------------------------------------------------------------------

    async def log_tool_call(
        self,
        *,
        run_id: str,
        tool_name: str,
        input_data: Any = None,
        output_data: Any = None,
    ) -> None:
        assert self._db is not None
        await self._db.execute(
            "INSERT INTO tool_calls (run_id, tool_name, input_data, output_data) "
            "VALUES (?, ?, ?, ?)",
            (
                run_id,
                tool_name,
                json.dumps(input_data) if input_data is not None else None,
                json.dumps(output_data) if output_data is not None else None,
            ),
        )
        await self._db.commit()

    async def log_keywords(self, *, run_id: str, keywords: list[str]) -> None:
        assert self._db is not None
        for kw in keywords:
            await self._db.execute(
                "INSERT INTO keywords_used (run_id, keyword) VALUES (?, ?)",
                (run_id, kw),
            )
        await self._db.commit()

    # -------------------------------------------------------------------
    # Export
    # -------------------------------------------------------------------

    async def export_json(self, *, run_id: str, path: Path | str) -> None:
        """Export jobs for a run as JSON."""
        jobs = await self.get_jobs(run_id=run_id)
        data = [job.model_dump() for job in jobs]
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(json.dumps(data, ensure_ascii=False, indent=2))

    async def export_csv(self, *, run_id: str, path: Path | str) -> None:
        """Export jobs for a run as CSV. tech_tags use | separator."""
        jobs = await self.get_jobs(run_id=run_id)
        if not jobs:
            Path(path).write_text("")
            return

        fieldnames = [
            "source", "title", "company", "url", "unique_hash", "location",
            "salary", "description", "requirements", "is_ai_engineer",
            "is_new_grad_or_intern", "tech_tags", "reason",
        ]
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            for job in jobs:
                row = {
                    "source": job.source,
                    "title": job.title,
                    "company": job.company,
                    "url": job.url,
                    "unique_hash": job.unique_hash,
                    "location": job.location or "",
                    "salary": job.salary or "",
                    "description": job.description,
                    "requirements": job.requirements or "",
                    "is_ai_engineer": job.is_ai_engineer,
                    "is_new_grad_or_intern": job.is_new_grad_or_intern,
                    "tech_tags": "|".join(job.tech_tags),
                    "reason": job.reason,
                }
                writer.writerow(row)
