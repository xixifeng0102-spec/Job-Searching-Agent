"""Classifier sub-agent — determines if a job is AI/ML and extracts skills.

Uses PydanticAI Agent with structured output (ClassificationResult) to classify
a JobDetail into a ClassifiedJob with is_ai_engineer, tech_tags, SkillPortrait.
"""

from __future__ import annotations

from pydantic import BaseModel, Field
from pydantic_ai import Agent

from src.config import Config, build_model
from src.models import ClassifiedJob, JobDetail, SkillPortrait

# ---------------------------------------------------------------------------
# Structured output schema (internal — merged into ClassifiedJob)
# ---------------------------------------------------------------------------


class ClassificationResult(BaseModel):
    """LLM output schema for job classification."""

    is_ai_engineer: bool
    is_new_grad_or_intern: bool
    tech_tags: list[str] = Field(default_factory=list)
    skill_portrait: SkillPortrait
    reason: str


# ---------------------------------------------------------------------------
# System prompt
# ---------------------------------------------------------------------------

_SYSTEM_PROMPT = """\
You are a job classification expert. Given a job posting (title, company, \
description, requirements), you must:

1. **is_ai_engineer** — True if the role is primarily about AI, machine learning, \
deep learning, NLP, computer vision, recommendation systems, data science with ML, \
LLM/GenAI, or MLOps. False for pure software engineering, frontend, backend, DevOps, \
marketing, or other non-AI roles.

2. **is_new_grad_or_intern** — True if the posting targets 校招 (campus recruitment), \
应届生 (new graduates), 实习 (internship), junior/entry-level, or explicitly states \
0-1 years experience. False otherwise.

3. **tech_tags** — Extract specific technologies, frameworks, and tools mentioned \
(e.g. Python, PyTorch, TensorFlow, BERT, GPT, Spark, Kubernetes). Keep tags concise \
and normalized (e.g. "PyTorch" not "pytorch framework").

4. **skill_portrait**:
   - core_skills: Required skills from the posting
   - nice_to_have: Optional/preferred skills
   - domain: Primary AI domain (NLP, CV, RecSys, MLOps, GenAI, Data Science, etc.) \
or null if not AI
   - years_hint: Experience level hint (e.g. "0-1", "1-3", "3-5", "校招", "实习") \
or null if not specified

5. **reason** — One sentence explaining your classification decision.

Respond ONLY with the structured JSON output, no extra text.\
"""


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


async def classify_job(job: JobDetail, *, config: Config) -> ClassifiedJob:
    """Classify a single job posting using the configured LLM.

    Returns a ClassifiedJob that merges the original JobDetail fields with
    the LLM's classification output.
    """
    model = build_model(config)

    agent: Agent[None, ClassificationResult] = Agent(
        model,
        output_type=ClassificationResult,
        system_prompt=_SYSTEM_PROMPT,
    )

    # Build user prompt from job fields
    parts = [
        f"Title: {job.title}",
        f"Company: {job.company}",
    ]
    if job.location:
        parts.append(f"Location: {job.location}")
    if job.salary:
        parts.append(f"Salary: {job.salary}")
    parts.append(f"Description: {job.description}")
    if job.requirements:
        parts.append(f"Requirements: {job.requirements}")

    user_prompt = "\n".join(parts)

    result = await agent.run(user_prompt)
    classification: ClassificationResult = result.output

    # Merge original job fields + classification into ClassifiedJob
    return ClassifiedJob(
        **job.model_dump(),
        is_ai_engineer=classification.is_ai_engineer,
        is_new_grad_or_intern=classification.is_new_grad_or_intern,
        tech_tags=classification.tech_tags,
        skill_portrait=classification.skill_portrait,
        reason=classification.reason,
    )
