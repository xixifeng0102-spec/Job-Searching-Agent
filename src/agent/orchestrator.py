"""Orchestrator — main PydanticAI Agent coordinating all tools.

Uses Agent.run() internally (which handles tool-call loops). After each
outer iteration, accumulates token usage and checks guardrails (budget
cap, empty-state abort). MAX_ITERATIONS prevents infinite loops.
"""

from __future__ import annotations

import logging

from pydantic_ai import Agent

from src.agent.guardrails import BudgetExhausted, EarlyAbort, GuardrailsChecker
from src.agent.pricing import TokenAccumulator
from src.agent.tools import ToolContext, make_tools
from src.config import Config, build_model
from src.models import ClassifiedJob
from src.observability import EventBus
from src.storage import Storage

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# System prompt
# ---------------------------------------------------------------------------

_SYSTEM_PROMPT = """\
You are an autonomous job search agent. Your goal is to find and collect \
job postings matching the user's query across multiple sources.

Available tools:
1. expand_query — expand user query into search keywords (call first)
2. search_jobs(keyword, site_name) — search a job site for a keyword
3. fetch_and_classify(site_name, stub_json) — fetch detail, classify, and store in ONE step
4. get_progress — check how many jobs collected so far

Workflow:
1. Call expand_query to generate 5-8 search keywords.
2. For each keyword, call search_jobs for each source: {sources}.
3. For each stub line returned, call fetch_and_classify(site_name, stub_json) — pass the stub JSON line directly. This tool fetches the full posting, classifies it, and stores it automatically.
4. Call get_progress periodically to track your collection.
5. Continue until you have 50+ jobs or exhausted all keywords × sources.
6. When done, say "DONE" and summarize what you collected.

Important:
- Pass each stub JSON line from search_jobs directly to fetch_and_classify — the tool handles everything internally.
- Skip duplicates (fetch_and_classify handles dedup automatically).
- If a search or fetch returns an error, try the next stub/keyword/source.
- Aim for ≥50 jobs total across all sources.\
"""


# ---------------------------------------------------------------------------
# Result
# ---------------------------------------------------------------------------


class OrchestratorResult:
    """Result of an orchestrator run."""

    def __init__(
        self,
        *,
        keywords_used: list[str],
        total_stored: int,
        by_source: dict[str, int],
        jobs: list[ClassifiedJob],
        budget_exhausted: bool = False,
        early_aborted: bool = False,
    ) -> None:
        self.keywords_used = keywords_used
        self.total_stored = total_stored
        self.by_source = by_source
        self.jobs = jobs
        self.budget_exhausted = budget_exhausted
        self.early_aborted = early_aborted


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


async def run_orchestrator(
    query: str,
    *,
    config: Config,
    event_bus: EventBus,
    storage: Storage,
    run_id: str,
) -> OrchestratorResult:
    """Run the main orchestrator agent.

    Builds a PydanticAI Agent with the 6 tools, runs it in a loop up to
    ``config.limits.max_iterations``, and checks guardrails after each
    iteration.
    """
    # --- Setup ----------------------------------------------------------------
    ctx = ToolContext(
        config=config,
        event_bus=event_bus,
        storage=storage,
        run_id=run_id,
    )
    tools = make_tools(ctx)

    if config.runtime.mock_llm and config.runtime.fixtures_dir is not None:
        # E2E mode: scripted model that calls tools in a realistic sequence
        from src.agent.mock_model import build_mock_model
        model = build_mock_model()
    else:
        model = build_model(config)
    accumulator = TokenAccumulator(config.model)
    guardrails = GuardrailsChecker(
        config=config,
        accumulator=accumulator,
    )

    await event_bus.emit("run_start", run_id=run_id, payload={"query": query})

    # --- Build agent ----------------------------------------------------------
    system = _SYSTEM_PROMPT.format(sources=", ".join(config.sources))
    agent: Agent[None, str] = Agent(
        model,
        system_prompt=system,
        tools=tools,
    )

    max_iters = config.limits.max_iterations
    keywords_used: list[str] = []
    budget_exhausted = False
    early_aborted = False
    messages = None  # conversation history across iterations

    # --- Iteration loop -------------------------------------------------------
    for iteration in range(1, max_iters + 1):
        try:
            prompt = (
                f"Find jobs matching: {query}"
                if iteration == 1
                else "Continue searching for more jobs. Call get_progress to check status."
            )

            result = await agent.run(
                prompt,
                message_history=messages,
            )
            all_msgs = result.all_messages()
            # Keep only the last 40 messages to prevent context bloat / TPM exhaustion.
            # The system prompt is always re-injected by PydanticAI, so truncation is safe.
            if len(all_msgs) > 40:
                messages = all_msgs[-40:]
            else:
                messages = all_msgs

            # Token accounting
            usage = result.usage()
            accumulator.add(
                input_tokens=usage.input_tokens or 0,
                output_tokens=usage.output_tokens or 0,
            )

            # Guardrails
            jobs = await storage.get_jobs(run_id=run_id)
            classified_count = sum(1 for j in jobs if j.is_ai_engineer)

            guardrails.check_budget()
            guardrails.check_empty_state(
                round_number=iteration,
                total_jobs=len(jobs),
                classified_jobs=classified_count,
            )

            # Check if the agent signals completion
            output_lower = result.output.lower()
            if "done" in output_lower or "complete" in output_lower:
                break

        except BudgetExhausted as exc:
            budget_exhausted = True
            await event_bus.emit(
                "budget_warning", run_id=run_id, payload={"message": str(exc)}
            )
            logger.warning("Budget exhausted: %s", exc)
            break

        except EarlyAbort as exc:
            early_aborted = True
            await event_bus.emit(
                "early_abort", run_id=run_id, payload={"message": str(exc)}
            )
            logger.warning("Early abort: %s", exc)
            break

    # --- Collect results ------------------------------------------------------
    final_jobs = await storage.get_jobs(run_id=run_id)
    by_source: dict[str, int] = {}
    for j in final_jobs:
        by_source[j.source] = by_source.get(j.source, 0) + 1

    return OrchestratorResult(
        keywords_used=keywords_used,
        total_stored=len(final_jobs),
        by_source=by_source,
        jobs=final_jobs,
        budget_exhausted=budget_exhausted,
        early_aborted=early_aborted,
    )
