"""Self-review sub-agent — final quality audit before output.

Uses PydanticAI Agent with structured output to review classified jobs and
return a list of job IDs that should be removed (duplicates, misclassified,
low-quality).
"""

from __future__ import annotations

from pydantic import BaseModel, Field
from pydantic_ai import Agent

from src.config import Config, build_model
from src.models import ClassifiedJob


# ---------------------------------------------------------------------------
# Structured output schema
# ---------------------------------------------------------------------------


class ReviewResult(BaseModel):
    """LLM output schema for self-review."""

    remove_ids: list[str] = Field(
        default_factory=list,
        description="unique_hash values of jobs to remove",
    )
    reasons: dict[str, str] = Field(
        default_factory=dict,
        description="Mapping of removed unique_hash → reason for removal",
    )


# ---------------------------------------------------------------------------
# System prompt
# ---------------------------------------------------------------------------

_SYSTEM_PROMPT = """\
You are a job listing quality auditor. Given a batch of classified job postings, \
review them and identify any that should be REMOVED from the final output.

Remove a job ONLY if it meets one or more of these criteria:
1. **Misclassified** — marked as is_ai_engineer=True but the description clearly \
has nothing to do with AI/ML/data science.
2. **Duplicate content** — two jobs with nearly identical title + company + \
description (keep the one with more detail, remove the other).
3. **Spam / placeholder** — the description is mostly boilerplate, placeholder \
text, or unrelated advertising.
4. **Incomplete** — the description is too short (<50 chars) to be a real posting.

Do NOT remove jobs just because they seem less interesting or competitive. \
Be conservative — only remove clearly problematic listings.

Return the unique_hash of each job to remove, along with a brief reason.\
"""


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


async def self_review(
    jobs: list[ClassifiedJob], *, config: Config
) -> list[str]:
    """Review classified jobs and return unique_hash values to remove.

    Returns a list of unique_hash strings for jobs that should be excluded
    from the final output.
    """
    if not jobs:
        return []

    model = build_model(config)

    agent: Agent[None, ReviewResult] = Agent(
        model,
        output_type=ReviewResult,
        system_prompt=_SYSTEM_PROMPT,
    )

    # Build a summary of all jobs for the LLM to review
    lines: list[str] = []
    for j in jobs:
        lines.append(
            f"[{j.unique_hash}] {j.title} @ {j.company} | "
            f"is_ai={j.is_ai_engineer} | tags={j.tech_tags}\n"
            f"  desc: {j.description[:200]}"
        )

    user_prompt = (
        f"Review the following {len(jobs)} job listings and identify any "
        f"that should be removed:\n\n" + "\n\n".join(lines)
    )

    result = await agent.run(user_prompt)
    review: ReviewResult = result.output

    # Ensure returned IDs are actually in the input set
    valid_hashes = {j.unique_hash for j in jobs}
    return [rid for rid in review.remove_ids if rid in valid_hashes]
