"""拉勾招聘 (lagou.com) site adapter.

Search pages are rendered HTML (requires Crawl4AI). Detail pages are also HTML.
Both are parsed with selectolax.
"""

from __future__ import annotations

import re
import urllib.parse

from selectolax.parser import HTMLParser

from src.adapters.base import BaseAdapter
from src.config import Config
from src.crawlers.stack import CrawlerStack
from src.models import JobDetail, JobStub


_SEARCH_URL = "https://www.lagou.com/zhaopin"
_MAX_PAGES = 3


class LagouAdapter(BaseAdapter):
    """Adapter for 拉勾招聘 (lagou.com)."""

    def __init__(
        self,
        *,
        config: Config,
        crawler: CrawlerStack | None = None,
    ) -> None:
        super().__init__(config=config, crawler=crawler, site_name="lagou")

    # ------------------------------------------------------------------
    # search
    # ------------------------------------------------------------------

    async def search(self, keyword: str) -> list[JobStub]:
        """Search lagou for *keyword*, returning de-duplicated stubs."""
        all_stubs: list[JobStub] = []

        for page in range(1, _MAX_PAGES + 1):
            filename = f"search_page_{page}.html"
            url = self._build_search_url(keyword, page)

            try:
                html = await self.fetch(url, filename=filename, render=True)
            except FileNotFoundError:
                break
            except Exception:
                self.record_failure()
                if self.tripped:
                    break
                continue

            stubs = self._parse_search_html(html)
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
        encoded = urllib.parse.quote(keyword)
        return f"{_SEARCH_URL}/{encoded}/{page}"

    @staticmethod
    def _extract_job_id(url: str) -> str:
        """Extract job ID from URL like /jobs/lg_800001.html."""
        match = re.search(r"/jobs/(lg_\w+)\.html", url)
        if match:
            return match.group(1)
        # Fallback: last path segment without extension
        path = urllib.parse.urlparse(url).path.rstrip("/")
        segment = path.rsplit("/", 1)[-1]
        return segment.replace(".html", "") if segment else path

    def _parse_search_html(self, html: str) -> list[JobStub]:
        """Parse lagou search results HTML into JobStub list."""
        parser = HTMLParser(html)
        items = parser.css("li.con_list_item")

        stubs: list[JobStub] = []
        for item in items:
            position_id = item.attributes.get("data-positionid", "")

            # Title + URL
            link = item.css_first("a.position_link")
            title = ""
            url = ""
            if link is not None:
                h3 = link.css_first("h3")
                title = h3.text().strip() if h3 else ""
                url = link.attributes.get("href", "")
                if url and not url.startswith("http"):
                    url = f"https://www.lagou.com{url}"

            # Location
            location_el = item.css_first("span.add em")
            location = location_el.text().strip() if location_el else None

            # Salary
            salary_el = item.css_first("span.money")
            salary = salary_el.text().strip() if salary_el else None

            # Company
            company_el = item.css_first(".company_name a")
            company = company_el.text().strip() if company_el else ""

            unique_hash = f"lagou:{position_id}" if position_id else f"lagou:{url}"

            stubs.append(
                JobStub(
                    source=self.site_name,
                    title=title,
                    company=company,
                    url=url,
                    unique_hash=unique_hash,
                    location=location,
                    salary=salary,
                )
            )
        return stubs

    @staticmethod
    def _parse_detail_html(html: str) -> str:
        """Extract job description text from a lagou detail page."""
        parser = HTMLParser(html)

        # Primary selector: .job-description inside .job_bt
        node = parser.css_first(".job_bt .job-description")
        if node is None:
            node = parser.css_first(".job-description")
        if node is None:
            node = parser.css_first(".job_bt")
        if node is None:
            node = parser.css_first(".job-detail")

        if node is not None:
            return node.text(separator="\n").strip()

        # Fallback: return full body text
        body = parser.css_first("body")
        if body is not None:
            return body.text(separator="\n").strip()

        return ""
