"""Query expander sub-agent — expands a user query into a keyword pool.

Uses PydanticAI Agent with structured output to generate 5–8 Chinese and
English synonym keywords from a natural-language job search query.
"""

from __future__ import annotations

from pydantic import BaseModel, Field
from pydantic_ai import Agent

from src.config import Config, build_model


# ---------------------------------------------------------------------------
# Structured output schema
# ---------------------------------------------------------------------------


class ExpansionResult(BaseModel):
    """LLM output schema for query expansion."""

    keywords: list[str] = Field(
        ...,
        min_length=3,
        max_length=15,
        description="5–8 expanded keywords/phrases in both Chinese and English",
    )


# ---------------------------------------------------------------------------
# System prompt
# ---------------------------------------------------------------------------

_SYSTEM_PROMPT = """\
You are a job search keyword expansion expert. Given a user's job search query, \
generate 5–8 expanded keywords or short phrases that cover synonyms, related \
titles, and translations between Chinese and English.

Rules:
1. Always include both Chinese and English variants.
2. Include common abbreviations and alternate job titles \
(e.g. "AI Engineer" → "算法工程师", "ML Engineer", "机器学习工程师", "人工智能").
3. If the query mentions experience level (校招, 实习, intern), include those \
variants too.
4. Keep each keyword concise — 1–4 words / 2–8 Chinese characters.
5. Do NOT repeat the original query verbatim as a keyword.
6. Respond ONLY with the structured JSON output, no extra text.\
"""


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


async def expand_query(query: str, *, config: Config) -> list[str]:
    """Expand a user query into a list of search keywords.

    Returns 5–8 keywords covering synonyms and translations.
    """
    model = build_model(config)

    agent: Agent[None, ExpansionResult] = Agent(
        model,
        output_type=ExpansionResult,
        system_prompt=_SYSTEM_PROMPT,
    )

    user_prompt = f"User query: {query}"

    result = await agent.run(user_prompt)
    return result.output.keywords
