"""Big-tech careers adapter — 字节跳动 / 阿里巴巴 / 腾讯.

Aggregates results from three company career APIs, each with its own
JSON response schema.  All three share the same ``BigTechAdapter`` so the
orchestrator only needs a single adapter instance.
"""

from __future__ import annotations

import json
import urllib.parse
from dataclasses import dataclass
from typing import Callable

from src.adapters.base import BaseAdapter
from src.config import Config
from src.crawlers.stack import CrawlerStack
from src.models import JobDetail, JobStub


# ---------------------------------------------------------------------------
# Per-company configuration
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _CompanyDef:
    """Describes one company's career API layout."""

    key: str  # short name used in fixture filenames
    label: str  # display name
    search_url: str
    build_params: Callable[[str, int], dict[str, str]]
    parse_search: Callable[[dict], list[dict]]
    # Field mapping  job → (title, id, city, salary, url)
    field_title: str
    field_id: str
    field_city: str
    field_salary: str
    field_url: str
    # Detail JSON paths
    detail_root: Callable[[dict], dict]
    field_desc: str
    field_req: str


def _bytedance_params(keyword: str, page: int) -> dict[str, str]:
    return {"keyword": keyword, "page": str(page), "page_size": "10", "type": "campus"}


def _alibaba_params(keyword: str, page: int) -> dict[str, str]:
    return {"keyword": keyword, "pageNo": str(page), "pageSize": "10"}


def _tencent_params(keyword: str, page: int) -> dict[str, str]:
    return {"keyword": keyword, "PageIndex": str(page), "PageSize": "10"}


_COMPANIES: list[_CompanyDef] = [
    _CompanyDef(
        key="bytedance",
        label="字节跳动",
        search_url="https://jobs.bytedance.com/api/v1/campus/position/list",
        build_params=_bytedance_params,
        parse_search=lambda d: d.get("data", {}).get("job_list", []),
        field_title="title",
        field_id="job_id",
        field_city="city",
        field_salary="salary",
        field_url="detail_url",
        detail_root=lambda d: d.get("data", {}),
        field_desc="description",
        field_req="requirements",
    ),
    _CompanyDef(
        key="alibaba",
        label="阿里巴巴",
        search_url="https://talent.alibaba.com/api/position/search",
        build_params=_alibaba_params,
        parse_search=lambda d: d.get("data", {}).get("resultList", []),
        field_title="name",
        field_id="positionId",
        field_city="workLocation",
        field_salary="salary",
        field_url="detailUrl",
        detail_root=lambda d: d.get("data", {}),
        field_desc="description",
        field_req="requirements",
    ),
    _CompanyDef(
        key="tencent",
        label="腾讯",
        search_url="https://careers.tencent.com/api/post/search",
        build_params=_tencent_params,
        parse_search=lambda d: d.get("Data", {}).get("Posts", []),
        field_title="RecruitPostName",
        field_id="PostId",
        field_city="LocationName",
        field_salary="Salary",
        field_url="PostURL",
        detail_root=lambda d: d.get("Data", {}),
        field_desc="Description",
        field_req="Requirement",
    ),
]

_MAX_PAGES = 1  # Each company returns 1 page in fixture mode; live can be extended


# ---------------------------------------------------------------------------
# Adapter
# ---------------------------------------------------------------------------


class BigTechAdapter(BaseAdapter):
    """Aggregating adapter for 字节跳动 / 阿里巴巴 / 腾讯 career APIs."""

    def __init__(
        self,
        *,
        config: Config,
        crawler: CrawlerStack | None = None,
    ) -> None:
        super().__init__(config=config, crawler=crawler, site_name="bigtech")

    # ------------------------------------------------------------------
    # search
    # ------------------------------------------------------------------

    async def search(self, keyword: str) -> list[JobStub]:
        """Search all three company APIs for *keyword*."""
        all_stubs: list[JobStub] = []

        for company in _COMPANIES:
            stubs = await self._search_company(company, keyword)
            all_stubs.extend(stubs)

        return all_stubs

    async def _search_company(
        self, company: _CompanyDef, keyword: str
    ) -> list[JobStub]:
        stubs: list[JobStub] = []

        for page in range(1, _MAX_PAGES + 1):
            filename = f"{company.key}_search_{page}.json"
            params = company.build_params(keyword, page)
            url = f"{company.search_url}?{urllib.parse.urlencode(params)}"

            try:
                raw = await self.fetch(url, filename=filename, render=False)
            except FileNotFoundError:
                break
            except Exception:
                self.record_failure()
                if self.tripped:
                    break
                continue

            parsed = self._parse_company_search(company, raw)
            if not parsed:
                break

            for stub in parsed:
                if not self.is_seen(stub.url):
                    self.mark_seen(stub.url)
                    stubs.append(stub)

            self.record_success()

        return stubs

    # ------------------------------------------------------------------
    # fetch_detail
    # ------------------------------------------------------------------

    async def fetch_detail(self, stub: JobStub) -> JobDetail:
        """Fetch the full detail for *stub* (JSON API)."""
        # Determine which company this stub belongs to
        company = self._company_for_stub(stub)
        job_id = stub.unique_hash.split(":", 1)[-1]
        filename = f"detail_{job_id}.json"

        try:
            raw = await self.fetch(stub.url, filename=filename, render=False)
            self.record_success()
        except Exception:
            self.record_failure()
            raise

        data = json.loads(raw)
        root = company.detail_root(data)
        description = root.get(company.field_desc, "")
        requirements = root.get(company.field_req)

        return JobDetail(
            source=self.site_name,
            title=stub.title,
            company=stub.company,
            url=stub.url,
            unique_hash=stub.unique_hash,
            location=stub.location,
            salary=stub.salary,
            description=description,
            requirements=requirements,
            raw_html=raw,
        )

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _parse_company_search(company: _CompanyDef, raw: str) -> list[JobStub]:
        data = json.loads(raw)
        items = company.parse_search(data)

        stubs: list[JobStub] = []
        for item in items:
            job_id = str(item.get(company.field_id, ""))
            url = item.get(company.field_url, "")
            unique_hash = f"bigtech:{job_id}"

            stubs.append(
                JobStub(
                    source="bigtech",
                    title=item.get(company.field_title, ""),
                    company=company.label,
                    url=url,
                    unique_hash=unique_hash,
                    location=item.get(company.field_city),
                    salary=item.get(company.field_salary),
                )
            )
        return stubs

    @staticmethod
    def _company_for_stub(stub: JobStub) -> _CompanyDef:
        """Resolve which _CompanyDef owns *stub* by checking its URL."""
        url = stub.url.lower()
        for company in _COMPANIES:
            if company.key in url or company.label in stub.company:
                return company
        # Fallback: try matching by job_id prefix
        job_id = stub.unique_hash.split(":", 1)[-1] if ":" in stub.unique_hash else ""
        for company, prefix in zip(_COMPANIES, ("bt_", "ali_", "tx_")):
            if job_id.startswith(prefix):
                return company
        # Default to first company definition
        return _COMPANIES[0]
