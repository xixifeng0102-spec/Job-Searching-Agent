"""Domain models for the Job Searching Agent."""

from __future__ import annotations

import datetime as dt
from typing import Any

from pydantic import BaseModel, Field


class JobStub(BaseModel):
    """Lightweight job listing from a search results page."""

    source: str
    title: str
    company: str
    url: str
    unique_hash: str
    location: str | None = None
    salary: str | None = None


class JobDetail(JobStub):
    """Full job posting with description pulled from the detail page."""

    description: str
    requirements: str | None = None
    raw_html: str | None = None


class SkillPortrait(BaseModel):
    """Extracted skill profile for a job posting."""

    core_skills: list[str]
    nice_to_have: list[str] = Field(default_factory=list)
    domain: str | None = None
    years_hint: str | None = None


class ClassifiedJob(JobDetail):
    """A job posting after LLM classification and skill extraction."""

    is_ai_engineer: bool
    is_new_grad_or_intern: bool
    tech_tags: list[str]
    skill_portrait: SkillPortrait
    reason: str


class RunEvent(BaseModel):
    """Semantic event emitted during a run_search execution."""

    type: str
    run_id: str
    seq: int
    timestamp: dt.datetime = Field(default_factory=lambda: dt.datetime.now(dt.timezone.utc))
    payload: Any | None = None
    tool_name: str | None = None


class DoneEventPayload(BaseModel):
    """Typed payload for the 'done' RunEvent."""

    run_id: str
    total_jobs: int
    by_source: dict[str, int]
    keywords_used: list[str]
    duration_seconds: float
    jobs: list[ClassifiedJob]


class RunReport(BaseModel):
    """Summary report for a completed run."""

    run_id: str
    query: str
    total_jobs: int
    by_source: dict[str, int]
    duration_seconds: float
    errors: list[dict[str, Any]] = Field(default_factory=list)
