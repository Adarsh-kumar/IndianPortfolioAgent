"""
Department of Economic Affairs: Monthly Economic Review (MER).

One page lists every issue in a year accordion, so discovery is a single request.

Release dates: the page shows none. Upload timestamps are not usable (issues from before the
site migration all carry a 2025 date, and recent ones range from the last days of the month
covered to early the next). So each issue is given a deliberately *conservative* date, the
last day of the month after the month it covers, and marked ``date_basis='conservative_lag'``.
A backtest using it can only err by acting later than it could have, never earlier.
"""
from __future__ import annotations

import calendar
import logging
import re
from collections.abc import Iterator
from datetime import date
from urllib.parse import urldefrag, urljoin

from bs4 import BeautifulSoup

from indian_portfolio_agent.acquire.http import PoliteClient
from indian_portfolio_agent.acquire.manifest import DocRef

log = logging.getLogger(__name__)

MER_URL = "https://dea.gov.in/reports-monthly-economic-report"
_MONTHS = {name: i for i, name in enumerate(calendar.month_name) if name}


def conservative_release(year: int, month: int) -> str:
    """Last day of the month following the one an issue covers."""
    y, m = (year + 1, 1) if month == 12 else (year, month + 1)
    return date(y, m, calendar.monthrange(y, m)[1]).isoformat()


def parse_mer_page(html: str, page_url: str = MER_URL) -> list[tuple[int, int, str]]:
    """Return (year, month, pdf_url) for every issue on the page."""
    out: list[tuple[int, int, str]] = []
    soup = BeautifulSoup(html, "html.parser")
    for body in soup.find_all("div", id=re.compile(r"^collapse\d{4}$")):
        year = int(body["id"][len("collapse"):])
        for label in body.select(".views-field-field-monthly-economic-month .field-content"):
            month = _MONTHS.get(label.get_text(strip=True).title())
            card = label.find_parent(class_=re.compile(r"col-lg-3")) or label.parent
            link = card.select_one("a[href$='.pdf'], a[href$='.PDF']") if card else None
            if month is None or link is None:
                log.warning("skipping unreadable MER entry %r (%d)", label.get_text(strip=True), year)
                continue
            url = urldefrag(urljoin(page_url, link["href"].strip()))[0]
            out.append((year, month, url))
    return out


def discover_dea_mer(
    client: PoliteClient, from_year: int = 2010, to_year: int = 9999, known: set[str] | None = None,
) -> Iterator[DocRef]:
    seen: set[str] = set()
    for year, month, url in parse_mer_page(client.get_text(MER_URL)):
        fiscal_year = year if month >= 4 else year - 1
        if not from_year <= fiscal_year <= to_year or url in seen:
            continue
        seen.add(url)
        yield DocRef(
            source="dea_mer", doc_type="dea_monthly_economic_review",
            title=f"Monthly Economic Review {calendar.month_name[month]} {year}", url=url,
            period_label=f"{year}-{month:02d}", fiscal_year=fiscal_year,
            published_date=conservative_release(year, month), date_basis="conservative_lag",
            landing_url=MER_URL,
        )
