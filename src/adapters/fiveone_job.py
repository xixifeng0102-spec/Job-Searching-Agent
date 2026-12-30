"""51job (前程无忧) site adapter.

Search uses the JSON API at ``/api/job/search-pc``.
Detail pages are standard HTML parsed with selectolax.
"""

from __future__ import annotations

import hashlib
import json
import urllib.parse

from selectolax.parser import HTMLParser

from src.adapters.base import BaseAdapter
from src.config import Config
from src.crawlers.stack import CrawlerStack
from src.models import JobDetail, JobStub


_SEARCH_URL = "https://we.51job.com/api/job/search-pc"
_DETAIL_URL = "https://we.51job.com/web/job-detail"
_MAX_PAGES = 3


class FiveOneJobAdapter(BaseAdapter):
    """Adapter for 51job (前程无忧)."""

    def __init__(
        self,
        *,
        config: Config,
        crawler: CrawlerStack | None = None,
    ) -> None:
        super().__init__(config=config, crawler=crawler, site_name="fiveone_job")

    # ------------------------------------------------------------------
    # search
    # ------------------------------------------------------------------

    async def search(self, keyword: str) -> list[JobStub]:
        """Search 51job for *keyword*, returning de-duplicated stubs."""
        all_stubs: list[JobStub] = []

        for page in range(1, _MAX_PAGES + 1):
            filename = f"search_page_{page}.json"
            url = self._build_search_url(keyword, page)

            try:
                raw = await self.fetch(url, filename=filename, render=False)
            except FileNotFoundError:
                # No more fixture pages
                break
            except Exception:
                self.record_failure()
                if self.tripped:
                    break
                continue

            stubs = self._parse_search_response(raw)
            if not stubs:
                break

            for stub in stubs:
                if not self.is_seen(stub.url):
                    self.mark_seen(stub.url)
                    all_stubs.append(stub)

            self.record_success()

        return all_stubs

    # ------------------------------------------------------------------
    # fetch_detail
    # ------------------------------------------------------------------

    async def fetch_detail(self, stub: JobStub) -> JobDetail:
        """Fetch the full job detail page for *stub*."""
        job_id = self._extract_job_id(stub.url)
        filename = f"detail_{job_id}.html"

        try:
            html = await self.fetch(stub.url, filename=filename, render=True)
            self.record_success()
        except Exception:
            self.record_failure()
            raise

        description = self._parse_detail_html(html)
        return JobDetail(
            source=self.site_name,
            title=stub.title,
            company=stub.company,
            url=stub.url,
            unique_hash=stub.unique_hash,
            location=stub.location,
            salary=stub.salary,
            description=description,
            raw_html=html,
        )

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _build_search_url(keyword: str, page: int) -> str:
        params = urllib.parse.urlencode({
            "keyword": keyword,
            "pageNum": str(page),
            "pageSize": "50",
        })
        return f"{_SEARCH_URL}?{params}"

    @staticmethod
    def _extract_job_id(url: str) -> str:
        parsed = urllib.parse.urlparse(url)
        qs = urllib.parse.parse_qs(parsed.query)
        ids = qs.get("jobId", [])
        if ids:
            return ids[0]
        # Fallback: hash the URL
        return hashlib.md5(url.encode()).hexdigest()[:12]

    def _parse_search_response(self, raw: str) -> list[JobStub]:
        """Parse 51job search API JSON into JobStub list."""
        data = json.loads(raw)
        items = (
            data.get("resultbody", {})
            .get("job", {})
            .get("items", [])
        )

        stubs: list[JobStub] = []
        for item in items:
            job_id = item.get("jobId", "")
            url = item.get("jobHref", f"{_DETAIL_URL}?jobId={job_id}")
            unique_hash = f"fiveone_job:{job_id}"

            stubs.append(
                JobStub(
                    source=self.site_name,
                    title=item.get("jobName", ""),
                    company=item.get("companyName", ""),
                    url=url,
                    unique_hash=unique_hash,
                    location=item.get("jobAreaString"),
                    salary=item.get("provideSalaryString"),
                )
            )
        return stubs

    @staticmethod
    def _parse_detail_html(html: str) -> str:
        """Extract job description text from a 51job detail page."""
        parser = HTMLParser(html)

        # Primary selector: .job_msg .bmsg
        node = parser.css_first(".bmsg.job_msg_txt")
        if node is None:
            node = parser.css_first(".job_msg")
        if node is None:
            node = parser.css_first(".job-detail")

        if node is not None:
            return node.text(separator="\n").strip()

        # Fallback: return full body text
        body = parser.css_first("body")
        if body is not None:
            return body.text(separator="\n").strip()

        return ""
