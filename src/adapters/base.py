"""SiteAdapter Protocol + BaseAdapter with fixtures routing.

BaseAdapter receives a ``Config`` and routes ``fetch()`` to local fixture
files when ``config.runtime.fixtures_dir`` is set, otherwise delegates to
the CrawlerStack.
"""

from __future__ import annotations

from pathlib import Path
from typing import Protocol, runtime_checkable

from src.config import Config
from src.crawlers.stack import CrawlerStack, CrawlResult
from src.models import JobDetail, JobStub


# ---------------------------------------------------------------------------
# Protocol
# ---------------------------------------------------------------------------


@runtime_checkable
class SiteAdapter(Protocol):
    """Interface that every site adapter must satisfy."""

    site_name: str

    async def search(self, keyword: str) -> list[JobStub]:
        """Return stubs from a keyword search."""
        ...

    async def fetch_detail(self, stub: JobStub) -> JobDetail:
        """Fetch full detail for a single stub."""
        ...


# ---------------------------------------------------------------------------
# BaseAdapter
# ---------------------------------------------------------------------------


class BaseAdapter:
    """Shared logic for all site adapters.

    Parameters
    ----------
    config:
        Application config (carries ``runtime.fixtures_dir``).
    crawler:
        CrawlerStack instance for live fetches.
    site_name:
        Short identifier used as the fixtures sub-directory name and
        source label (e.g. ``"fiveone_job"``).
    circuit_breaker_threshold:
        Number of consecutive failures before the adapter trips.
    """

    site_name: str

    def __init__(
        self,
        *,
        config: Config,
        crawler: CrawlerStack | None = None,
        site_name: str,
        circuit_breaker_threshold: int = 5,
    ) -> None:
        self.config = config
        self._crawler = crawler
        self.site_name = site_name
        self._seen_urls: set[str] = set()
        self._consecutive_failures: int = 0
        self._circuit_breaker_threshold = circuit_breaker_threshold
        self._tripped = False

    # ------------------------------------------------------------------
    # URL de-duplication
    # ------------------------------------------------------------------

    def is_seen(self, url: str) -> bool:
        return url in self._seen_urls

    def mark_seen(self, url: str) -> None:
        self._seen_urls.add(url)

    # ------------------------------------------------------------------
    # Circuit breaker
    # ------------------------------------------------------------------

    @property
    def tripped(self) -> bool:
        return self._tripped

    def record_success(self) -> None:
        self._consecutive_failures = 0

    def record_failure(self) -> None:
        self._consecutive_failures += 1
        if self._consecutive_failures >= self._circuit_breaker_threshold:
            self._tripped = True

    # ------------------------------------------------------------------
    # Fetch — fixtures or live
    # ------------------------------------------------------------------

    async def fetch(self, url: str, *, filename: str, render: bool = True, run_id: str = "") -> str:
        """Fetch HTML/JSON content for *url*.

        If ``config.runtime.fixtures_dir`` is set, reads from
        ``<fixtures_dir>/<site_name>/<filename>`` instead of hitting the
        network.  Otherwise delegates to the CrawlerStack.

        Parameters
        ----------
        url:
            The target URL (used only for live fetches).
        filename:
            Basename used to locate the fixture file (e.g.
            ``"search_page_1.json"`` or ``"detail_12345.html"``).
        render:
            Passed through to CrawlerStack (ignored in fixtures mode).
        run_id:
            Run identifier forwarded to CrawlerStack error events.

        Returns
        -------
        str
            Raw HTML or JSON text content.
        """
        fixtures_dir = self.config.runtime.fixtures_dir
        if fixtures_dir is not None:
            return self._read_fixture(fixtures_dir, filename)

        # Live mode — crawler required
        if self._crawler is None:
            raise RuntimeError(
                f"CrawlerStack not provided for live fetch in adapter '{self.site_name}'"
            )
        result: CrawlResult = await self._crawler.fetch(url, render=render, run_id=run_id)
        return result.html

    # ------------------------------------------------------------------
    # Fixture helpers
    # ------------------------------------------------------------------

    def _read_fixture(self, fixtures_dir: Path, filename: str) -> str:
        # Try site-specific subdirectory first (CLI: fixtures_dir=tests/fixtures/)
        site_path = fixtures_dir / self.site_name / filename
        if site_path.exists():
            return site_path.read_text(encoding="utf-8")
        # Fall back to direct path (tests: fixtures_dir=tests/fixtures/<site>/)
        direct_path = fixtures_dir / filename
        if direct_path.exists():
            return direct_path.read_text(encoding="utf-8")
        raise FileNotFoundError(f"Fixture file not found: {site_path}")
