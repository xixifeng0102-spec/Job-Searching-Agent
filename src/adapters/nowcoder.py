"""牛客网 (nowcoder.com) site adapter.

Search uses a JSON API. Detail pages are HTML parsed with selectolax.
"""

from __future__ import annotations

import json
import re
import urllib.parse

from selectolax.parser import HTMLParser

from src.adapters.base import BaseAdapter
from src.config import Config
from src.crawlers.stack import CrawlerStack
from src.models import JobDetail, JobStub


_SEARCH_URL = "https://www.nowcoder.com/api/job/search"
_MAX_PAGES = 3


class NowcoderAdapter(BaseAdapter):
    """Adapter for 牛客网 (nowcoder.com)."""

    def __init__(
        self,
        *,
        config: Config,
        crawler: CrawlerStack | None = None,
    ) -> None:
        super().__init__(config=config, crawler=crawler, site_name="nowcoder")

    # ------------------------------------------------------------------
    # search
    # ------------------------------------------------------------------

    async def search(self, keyword: str) -> list[JobStub]:
        """Search nowcoder for *keyword*, returning de-duplicated stubs."""
        all_stubs: list[JobStub] = []

        for page in range(1, _MAX_PAGES + 1):
            filename = f"search_page_{page}.json"
            url = self._build_search_url(keyword, page)

            try:
                raw = await self.fetch(url, filename=filename, render=False)
            except FileNotFoundError:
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
            "query": keyword,
            "page": str(page),
            "pageSize": "20",
            "type": "job",
        })
        return f"{_SEARCH_URL}?{params}"

    @staticmethod
    def _extract_job_id(url: str) -> str:
        """Extract job ID from URL like /jobs/detail/nc_300001."""
        match = re.search(r"/jobs/detail/(nc_\w+)", url)
        if match:
            return match.group(1)
        # Fallback: use last path segment
        path = urllib.parse.urlparse(url).path.rstrip("/")
        return path.rsplit("/", 1)[-1] if "/" in path else path

    def _parse_search_response(self, raw: str) -> list[JobStub]:
        """Parse nowcoder search API JSON into JobStub list."""
        data = json.loads(raw)
        items = data.get("data", {}).get("records", [])

        stubs: list[JobStub] = []
        for item in items:
            job_id = item.get("jobId", "")
            url = item.get(
                "detailUrl",
                f"https://www.nowcoder.com/jobs/detail/{job_id}",
            )
            unique_hash = f"nowcoder:{job_id}"

            stubs.append(
                JobStub(
                    source=self.site_name,
                    title=item.get("jobName", ""),
                    company=item.get("companyName", ""),
                    url=url,
                    unique_hash=unique_hash,
                    location=item.get("city"),
                    salary=item.get("salary"),
                )
            )
        return stubs

    @staticmethod
    def _parse_detail_html(html: str) -> str:
        """Extract job description text from a nowcoder detail page."""
        parser = HTMLParser(html)

        # Primary selector: .job-description
        node = parser.css_first(".job-description")
        if node is None:
            node = parser.css_first(".job-detail-body")
        if node is None:
            node = parser.css_first(".job-content")

        if node is not None:
            return node.text(separator="\n").strip()

        # Fallback: return full body text
        body = parser.css_first("body")
        if body is not None:
            return body.text(separator="\n").strip()

        return ""
