"""CLI entry point for the Job Searching Agent.

Usage:
    uv run python run.py --query "AI Engineer 校招"
    uv run python run.py --query "AI Engineer" --dry-run --fixtures --mock-llm
    uv run python run.py --query "AI Engineer" --fixtures --mock-llm --no-render
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
import webbrowser
from pathlib import Path
from uuid import uuid4

from dotenv import load_dotenv

load_dotenv()


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="AI Engineer Job Searching Agent — crawl, classify, and report.",
    )
    parser.add_argument(
        "--query",
        default="AI Engineer 校招",
        help="Natural-language job search query (default: 'AI Engineer 校招').",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Only run query expansion and print keywords — no crawling or classification.",
    )
    parser.add_argument(
        "--no-render",
        action="store_true",
        help="Disable browser rendering (Crawl4AI / Firecrawl) — httpx only.",
    )
    parser.add_argument(
        "--fixtures",
        action="store_true",
        help="Use offline HTML/JSON fixtures instead of live network requests.",
    )
    parser.add_argument(
        "--mock-llm",
        action="store_true",
        help="Use PydanticAI TestModel instead of a real LLM (fully offline).",
    )
    return parser


async def _dry_run(query: str, *, mock_llm: bool) -> None:
    """Run query expansion only and print the keyword pool."""
    from rich.console import Console
    from rich.panel import Panel

    from src.agent.query_expander import expand_query
    from src.config import Config, RuntimeConfig

    console = Console()
    config = Config(runtime=RuntimeConfig(mock_llm=mock_llm))

    console.print(f"\n[bold]Dry-run mode[/bold] — expanding query: [cyan]{query}[/cyan]\n")

    keywords = await expand_query(query, config=config)

    console.print(Panel(
        "\n".join(f"  • {kw}" for kw in keywords),
        title="Expanded Keywords",
        border_style="green",
    ))
    console.print(f"\n[dim]{len(keywords)} keywords generated. No crawling performed.[/dim]\n")


async def _full_run(
    query: str,
    *,
    run_id: str,
    no_render: bool,
    fixtures: bool,
    mock_llm: bool,
) -> None:
    """Execute a full search run: crawl → classify → export → report."""
    from rich.console import Console
    from rich.panel import Panel

    from src.config import Config, RuntimeConfig, load_config
    from src.core import run_search
    from src.models import DoneEventPayload
    from src.observability import render_report
    from src.storage import Storage

    console = Console(stderr=True)

    # Load config and inject runtime flags
    config = load_config()
    config.runtime = RuntimeConfig(
        fixtures_dir=Path("tests/fixtures") if fixtures else None,
        mock_llm=mock_llm,
    )
    if no_render:
        config.features.render = False

    # Initialize storage and fix orphans
    storage = Storage()
    await storage.initialize()
    orphans = await storage.fix_orphan_runs()
    if orphans:
        console.print(f"[yellow]Fixed {orphans} orphaned run(s) from previous crash.[/yellow]")

    # Consume the event stream
    done_payload: DoneEventPayload | None = None
    error_count = 0

    try:
        async for event in run_search(query, config, run_id, storage=storage):
            if event.type == "done" and event.payload is not None:
                done_payload = DoneEventPayload.model_validate(event.payload)
            elif event.type == "error":
                error_count += 1
    except Exception as exc:
        console.print(Panel(
            f"[bold red]Fatal error during search:[/bold red]\n\n{exc}\n\n"
            "[dim]Possible causes:\n"
            "  • Network connectivity issues\n"
            "  • All site adapters returned errors (full meltdown)\n"
            "  • LLM API key missing or invalid\n"
            "  • Budget limit reached\n\n"
            "Suggestions:\n"
            "  • Check .env for valid API keys\n"
            "  • Try --fixtures --mock-llm for offline mode\n"
            "  • Check logs/events.jsonl for details[/dim]",
            title="Search Failed",
            border_style="red",
        ))
        await storage.close()
        sys.exit(1)

    # Export results
    if done_payload and done_payload.jobs:
        output_dir = Path("output")
        output_dir.mkdir(parents=True, exist_ok=True)

        json_path = output_dir / "jobs.json"
        csv_path = output_dir / "jobs.csv"

        await storage.export_json(run_id=run_id, path=json_path)
        await storage.export_csv(run_id=run_id, path=csv_path)

        console.print(f"\n[green]✓[/green] {done_payload.total_jobs} jobs exported to {json_path} and {csv_path}")
        for source, count in done_payload.by_source.items():
            console.print(f"  {source}: {count}")
    else:
        console.print(Panel(
            "[bold yellow]No jobs found.[/bold yellow]\n\n"
            "[dim]Possible causes:\n"
            "  • All adapters failed (check logs/events.jsonl)\n"
            "  • Query too specific — try broader terms\n"
            "  • Fixtures directory empty (with --fixtures)\n\n"
            "Suggestions:\n"
            "  • Run without --fixtures for live data\n"
            "  • Check adapter error logs\n"
            "  • Try a different query[/dim]",
            title="No Results",
            border_style="yellow",
        ))

    if error_count:
        console.print(f"\n[yellow]⚠ {error_count} error(s) occurred during the run. See logs/events.jsonl[/yellow]")

    # Render HTML report
    report_path = render_report(run_id)
    if report_path:
        console.print(f"[green]✓[/green] Report: {report_path}")
        try:
            webbrowser.open(f"file://{Path(report_path).resolve()}")
        except Exception:
            pass  # Don't fail if browser can't open

    await storage.close()


def main() -> None:
    parser = _build_parser()
    args = parser.parse_args()

    run_id = uuid4().hex

    if args.dry_run:
        asyncio.run(_dry_run(args.query, mock_llm=args.mock_llm))
    else:
        asyncio.run(_full_run(
            args.query,
            run_id=run_id,
            no_render=args.no_render,
            fixtures=args.fixtures,
            mock_llm=args.mock_llm,
        ))


if __name__ == "__main__":
    main()
