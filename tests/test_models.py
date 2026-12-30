"""Tests for src/models.py — Pydantic domain models."""

from __future__ import annotations

import datetime as dt
from typing import Any

import pytest

from src.models import (
    ClassifiedJob,
    DoneEventPayload,
    JobDetail,
    JobStub,
    RunEvent,
    RunReport,
    SkillPortrait,
)


# ---------- JobStub ----------


class TestJobStub:
    def test_required_fields(self) -> None:
        stub = JobStub(
            source="51job",
            title="AI Engineer",
            company="Acme Corp",
            url="https://example.com/job/1",
            unique_hash="abc123",
        )
        assert stub.source == "51job"
        assert stub.title == "AI Engineer"
        assert stub.company == "Acme Corp"
        assert stub.url == "https://example.com/job/1"
        assert stub.unique_hash == "abc123"

    def test_optional_fields_default_none(self) -> None:
        stub = JobStub(
            source="lagou",
            title="Data Scientist",
            company="BigCo",
            url="https://example.com/job/2",
            unique_hash="def456",
        )
        assert stub.location is None
        assert stub.salary is None


# ---------- JobDetail ----------


class TestJobDetail:
    def test_extends_stub(self) -> None:
        detail = JobDetail(
            source="nowcoder",
            title="ML Engineer",
            company="DeepCo",
            url="https://example.com/job/3",
            unique_hash="ghi789",
            description="Full job description here.",
        )
        assert detail.description == "Full job description here."
        # inherits stub fields
        assert detail.source == "nowcoder"

    def test_optional_detail_fields(self) -> None:
        detail = JobDetail(
            source="nowcoder",
            title="ML Engineer",
            company="DeepCo",
            url="https://example.com/job/3",
            unique_hash="ghi789",
            description="desc",
        )
        assert detail.requirements is None
        assert detail.raw_html is None


# ---------- SkillPortrait ----------


class TestSkillPortrait:
    def test_construction(self) -> None:
        sp = SkillPortrait(
            core_skills=["Python", "PyTorch"],
            nice_to_have=["Rust"],
            domain="NLP",
            years_hint="0-2",
        )
        assert sp.core_skills == ["Python", "PyTorch"]
        assert sp.nice_to_have == ["Rust"]
        assert sp.domain == "NLP"
        assert sp.years_hint == "0-2"

    def test_defaults(self) -> None:
        sp = SkillPortrait(core_skills=["Python"])
        assert sp.nice_to_have == []
        assert sp.domain is None
        assert sp.years_hint is None


# ---------- ClassifiedJob ----------


class TestClassifiedJob:
    def _make_classified(self, **overrides: Any) -> ClassifiedJob:
        defaults: dict[str, Any] = {
            "source": "51job",
            "title": "AI Engineer",
            "company": "Acme",
            "url": "https://example.com/1",
            "unique_hash": "h1",
            "description": "desc",
            "is_ai_engineer": True,
            "is_new_grad_or_intern": True,
            "tech_tags": ["Python", "TensorFlow"],
            "skill_portrait": SkillPortrait(core_skills=["Python"]),
            "reason": "matches criteria",
        }
        defaults.update(overrides)
        return ClassifiedJob(**defaults)

    def test_classified_fields(self) -> None:
        cj = self._make_classified()
        assert cj.is_ai_engineer is True
        assert cj.is_new_grad_or_intern is True
        assert "Python" in cj.tech_tags
        assert cj.skill_portrait.core_skills == ["Python"]
        assert cj.reason == "matches criteria"

    def test_inherits_detail(self) -> None:
        cj = self._make_classified()
        assert cj.description == "desc"
        assert cj.source == "51job"


# ---------- RunEvent ----------


class TestRunEvent:
    """RunEvent must support all type variants."""

    @pytest.mark.parametrize(
        "event_type",
        [
            "run_start",
            "run_end",
            "tool_call_start",
            "tool_call_end",
            "progress",
            "error",
            "budget_warning",
            "early_abort",
            "done",
        ],
    )
    def test_all_type_variants(self, event_type: str) -> None:
        ev = RunEvent(
            type=event_type,
            run_id="run-001",
            seq=0,
        )
        assert ev.type == event_type
        assert ev.run_id == "run-001"
        assert ev.seq == 0

    def test_optional_payload(self) -> None:
        ev = RunEvent(type="progress", run_id="run-001", seq=1, payload={"pct": 50})
        assert ev.payload == {"pct": 50}

    def test_payload_defaults_none(self) -> None:
        ev = RunEvent(type="run_start", run_id="run-001", seq=0)
        assert ev.payload is None

    def test_timestamp_auto(self) -> None:
        ev = RunEvent(type="run_start", run_id="run-001", seq=0)
        assert isinstance(ev.timestamp, dt.datetime)

    def test_optional_tool_name(self) -> None:
        ev = RunEvent(
            type="tool_call_start",
            run_id="run-001",
            seq=2,
            tool_name="search_jobs",
        )
        assert ev.tool_name == "search_jobs"


# ---------- DoneEventPayload ----------


class TestDoneEventPayload:
    def _make_payload(self) -> dict[str, Any]:
        return {
            "run_id": "run-001",
            "total_jobs": 55,
            "by_source": {"51job": 30, "lagou": 25},
            "keywords_used": ["AI Engineer", "机器学习"],
            "duration_seconds": 120.5,
            "jobs": [
                {
                    "source": "51job",
                    "title": "AI Engineer",
                    "company": "Acme",
                    "url": "https://example.com/1",
                    "unique_hash": "h1",
                    "description": "desc",
                    "is_ai_engineer": True,
                    "is_new_grad_or_intern": True,
                    "tech_tags": ["Python"],
                    "skill_portrait": {"core_skills": ["Python"]},
                    "reason": "good",
                }
            ],
        }

    def test_round_trip(self) -> None:
        """DoneEventPayload can be constructed from a dict and serialised back."""
        data = self._make_payload()
        payload = DoneEventPayload(**data)
        assert payload.run_id == "run-001"
        assert payload.total_jobs == 55
        assert payload.by_source == {"51job": 30, "lagou": 25}
        assert payload.keywords_used == ["AI Engineer", "机器学习"]
        assert payload.duration_seconds == 120.5
        assert len(payload.jobs) == 1
        assert isinstance(payload.jobs[0], ClassifiedJob)

        # Round-trip via dict
        dumped = payload.model_dump()
        restored = DoneEventPayload(**dumped)
        assert restored == payload

    def test_from_dict_round_trip(self) -> None:
        """model_validate → model_dump cycle produces identical data."""
        data = self._make_payload()
        p1 = DoneEventPayload.model_validate(data)
        p2 = DoneEventPayload.model_validate(p1.model_dump())
        assert p1 == p2


# ---------- RunReport ----------


class TestRunReport:
    def test_construction(self) -> None:
        report = RunReport(
            run_id="run-001",
            query="AI Engineer 校招",
            total_jobs=55,
            by_source={"51job": 30, "lagou": 25},
            duration_seconds=120.5,
            errors=[],
        )
        assert report.run_id == "run-001"
        assert report.query == "AI Engineer 校招"
        assert report.total_jobs == 55
