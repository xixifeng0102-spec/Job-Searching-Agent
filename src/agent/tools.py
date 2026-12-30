"""PydanticAI tools for the orchestrator agent.

Tools use a stash pattern: fetch_detail stores the full JobDetail in memory
and returns only a short detail_id + summary to the LLM. classify_and_store
takes the detail_id, looks up the stashed object, classifies, and stores —
no massive JSON round-trip through the LLM context window.

Tools
-----
- search_jobs(keyword, site_name) → list of stub summaries (one line each)
- fetch_detail(site_name, stub_json) → detail_id + short summary
- classify_and_store(detail_id) → status string (classifies + stores atomically)
- get_progress() → progress dict string
- expand_query(query) → list[str] keywords
"""

from __future__ import annotations

from typing import Any, Callable, Coroutine

from src.adapters.base import BaseAdapter
from src.adapters.bigtech import BigTechAdapter
from src.adapters.fiveone_job import FiveOneJobAdapter
from src.adapters.lagou import LagouAdapter
from src.adapters.nowcoder import NowcoderAdapter
from src.adapters.shixiseng import ShixisengAdapter
from src.agent.classifier import classify_job
from src.agent.query_expander import expand_query as _expand_query
from src.config import Config
from src.crawlers.politeness import PolitenessManager
from src.crawlers.stack import CrawlerStack
from src.models import ClassifiedJob, JobDetail, JobStub
from src.observability import EventBus
from src.storage import Storage


# ---------------------------------------------------------------------------
# Adapter registry
# ---------------------------------------------------------------------------

_ADAPTER_CLASSES: dict[str, type[BaseAdapter]] = {
    "fiveone_job": FiveOneJobAdapter,
    "shixiseng": ShixisengAdapter,
    "nowcoder": NowcoderAdapter,
    "lagou": LagouAdapter,
    "bigtech": BigTechAdapter,
}


def _get_adapter(
    site_name: str, config: Config, crawler: CrawlerStack | None = None
) -> BaseAdapter:
    cls = _ADAPTER_CLASSES.get(site_name)
    if cls is None:
        raise ValueError(f"Unknown site adapter: {site_name!r}")
    return cls(config=config, crawler=crawler)


# ---------------------------------------------------------------------------
# Tool context — shared state passed to all tools
# ---------------------------------------------------------------------------


class ToolContext:
    """Holds shared references that every tool needs."""

    def __init__(
        self,
        *,
        config: Config,
        event_bus: EventBus,
        storage: Storage,
        run_id: str,
    ) -> None:
        self.config = config
        self.event_bus = event_bus
        self.storage = storage
        self.run_id = run_id
        # Cache adapter instances per site
        self._adapters: dict[str, BaseAdapter] = {}
        # Shared CrawlerStack for live mode
        self._crawler: CrawlerStack | None = None
        if config.runtime.fixtures_dir is None:
            politeness = PolitenessManager()
            self._crawler = CrawlerStack(
                bus=event_bus,
                politeness=politeness,
                timeout=config.limits.request_timeout_seconds,
            )


    def get_adapter(self, site_name: str) -> BaseAdapter:
        if site_name not in self._adapters:
            self._adapters[site_name] = _get_adapter(
                site_name, self.config, crawler=self._crawler
            )
        return self._adapters[site_name]


# ---------------------------------------------------------------------------
# Event-emitting wrapper
# ---------------------------------------------------------------------------


async def _emit_start(ctx: ToolContext, tool_name: str, input_data: Any = None) -> None:
    await ctx.event_bus.emit(
        "tool_call_start",
        run_id=ctx.run_id,
        tool_name=tool_name,
        payload={"input": input_data},
    )


async def _emit_end(ctx: ToolContext, tool_name: str, output_data: Any = None) -> None:
    await ctx.event_bus.emit(
        "tool_call_end",
        run_id=ctx.run_id,
        tool_name=tool_name,
        payload={"output": str(output_data)[:500]},
    )


async def _emit_error(ctx: ToolContext, tool_name: str, error: Exception) -> None:
    await ctx.event_bus.emit(
        "error",
        run_id=ctx.run_id,
        tool_name=tool_name,
        payload={"error": str(error), "tool": tool_name},
    )


# ---------------------------------------------------------------------------
# Tool implementations
# ---------------------------------------------------------------------------


def make_tools(ctx: ToolContext) -> list[Callable[..., Coroutine[Any, Any, Any]]]:
    """Build and return the 6 tool callables bound to *ctx*."""

    async def search_jobs(keyword: str, site_name: str) -> str:
        """Search a job site for *keyword*. Returns one line per stub (compact)."""
        await _emit_start(ctx, "search_jobs", {"keyword": keyword, "site_name": site_name})
        try:
            adapter = ctx.get_adapter(site_name)
            stubs = await adapter.search(keyword)
            import json
            lines = []
            for s in stubs:
                lines.append(json.dumps(
                    {"unique_hash": s.unique_hash, "title": s.title,
                     "company": s.company, "url": s.url, "source": s.source},
                    ensure_ascii=False,
                ))
            await _emit_end(ctx, "search_jobs", f"{len(stubs)} stubs")
            return "\n".join(lines) if lines else "0 results"
        except Exception as exc:
            await _emit_error(ctx, "search_jobs", exc)
            return f"error: {exc!s}"

    async def fetch_and_classify(site_name: str, stub_json: str) -> str:
        """Fetch detail for a stub, classify it, and store. All-in-one.

        Pass the stub JSON line from search_jobs. Returns insertion status.
        The full job detail never enters the LLM context.
        """
        await _emit_start(ctx, "fetch_and_classify", {"site_name": site_name})
        try:
            stub = JobStub.model_validate_json(stub_json)
            adapter = ctx.get_adapter(site_name)
            detail = await adapter.fetch_detail(stub)
            await _emit_end(ctx, "fetch_and_classify", f"fetched: {detail.title} @ {detail.company}")

            classified = await classify_job(detail, config=ctx.config)
            inserted = await ctx.storage.store_job(classified, run_id=ctx.run_id)
            status = (
                f"inserted (ai={classified.is_ai_engineer}, tags={classified.tech_tags[:3]})"
                if inserted
                else "skipped (duplicate)"
            )
            return status
        except Exception as exc:
            await _emit_error(ctx, "fetch_and_classify", exc)
            return f"error: {exc!s}"

    async def get_progress() -> str:
        """Get current run progress. Returns JSON with stored job count."""
        await _emit_start(ctx, "get_progress")
        try:
            jobs = await ctx.storage.get_jobs(run_id=ctx.run_id)
            import json
            result = json.dumps({
                "run_id": ctx.run_id,
                "total_stored": len(jobs),
                "by_source": _count_by_source(jobs),
            })
            await _emit_end(ctx, "get_progress", f"{len(jobs)} jobs")
            return result
        except Exception as exc:
            await _emit_error(ctx, "get_progress", exc)
            return f'{{"error": "{exc!s}"}}'

    async def expand_query(query: str) -> list[str]:
        """Expand a user query into search keywords."""
        await _emit_start(ctx, "expand_query", {"query": query})
        try:
            keywords = await _expand_query(query, config=ctx.config)
            await _emit_end(ctx, "expand_query", keywords)
            return keywords
        except Exception as exc:
            await _emit_error(ctx, "expand_query", exc)
            return []

    return [search_jobs, fetch_and_classify, get_progress, expand_query]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _count_by_source(jobs: list[ClassifiedJob]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for j in jobs:
        counts[j.source] = counts.get(j.source, 0) + 1
    return counts
