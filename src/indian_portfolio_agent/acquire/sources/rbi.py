"""
Reserve Bank of India: monetary policy statements and MPC minutes, Financial Stability
Reports, and the Annual Report.

rbi.org.in archive pages are ASP.NET forms. The year tabs call ``GetYear(y)``, which fills a
hidden ``hdnYear`` field and clicks the page's own submit button. ``fetch_year`` submits that
same form, which is exactly what a visitor's browser sends. Nothing is bypassed.

Policy documents and reports are announced through *press release* pages. Each page carries
the release date (``Date : Jan 24, 2012``), a title and usually a PDF attachment, so the date
is read from the document's own page (``date_basis='header'``).

Access: rbi.org.in pages are served normally, but the PDF host (rbidocs.rbi.org.in) answers
scripted requests with an F5 bot-defense JavaScript challenge. That is an access control, so it is
not worked around. Policy statements and minutes do not need the PDF: the press-release page holds
the same full text, and that page is what is stored. Annual Reports exist only as PDFs on the
protected host, so they are marked ``fetch_mode='manual'`` for the user to download in a browser.

Not covered yet: the monthly RBI Bulletin (a 2 MB multi-section postback page) and the
post-policy press-conference transcripts.
"""
from __future__ import annotations

import logging
import re
from collections.abc import Iterator
from dataclasses import dataclass
from datetime import date, datetime
from urllib.parse import parse_qs, urldefrag, urljoin, urlparse

from bs4 import BeautifulSoup

from indian_portfolio_agent.acquire.http import FetchError, HostGivenUp, PoliteClient
from indian_portfolio_agent.acquire.manifest import DocRef

log = logging.getLogger(__name__)

BASE = "https://www.rbi.org.in/Scripts/"
PR_URL = BASE + "BS_PressReleaseDisplay.aspx?prid={}"
POLICY_PAGE = BASE + "Annualpolicy.aspx"
FSR_PAGE = BASE + "FsReports.aspx"
AR_PAGE = BASE + "AnnualReportPublications.aspx"

_YEAR_TAB = re.compile(r"GetYear\(['\"](\d{4})['\"]\)")
_DATE = re.compile(r"Date\s*:\s*([A-Za-z]{3,9}\.?\s+\d{1,2},\s+\d{4})")


# ── forms and pages ──────────────────────────────────────────────────────

def available_years(html: str) -> list[int]:
    """Years offered by the page's year tabs, newest first."""
    soup = BeautifulSoup(html, "html.parser")
    years = {int(m.group(1)) for a in soup.find_all("a", onclick=True)
             if (m := _YEAR_TAB.search(a["onclick"]))}
    return sorted(years, reverse=True)


def build_year_form(html: str, page_url: str, year: int) -> tuple[str, dict[str, str]]:
    """(action_url, fields) for the request the page's own year button would send."""
    soup = BeautifulSoup(html, "html.parser")
    form = soup.find("form")
    action = urljoin(page_url, form.get("action", "")) if form else page_url
    data = {i["name"]: i.get("value", "") for i in soup.find_all("input", attrs={"name": True})
            if i.get("type") == "hidden"}
    btn = soup.find("input", attrs={"name": "btn"})
    if btn is not None:
        data["btn"] = btn.get("value", "")
    data["hdnYear"] = str(year)
    return action, data


def fetch_year(client: PoliteClient, page_url: str, year: int, *, landing_html: str | None = None) -> str:
    html = landing_html if landing_html is not None else client.get_text(page_url)
    action, data = build_year_form(html, page_url, year)
    return client.post_form(action, data)


def press_release_ids(html: str) -> list[int]:
    """prids of press-release links on an archive page, in page order, deduplicated."""
    seen: dict[int, None] = {}
    for a in BeautifulSoup(html, "html.parser").find_all("a", href=True):
        if "pressreleasedisplay" not in a["href"].lower():
            continue
        qs = parse_qs(urlparse(a["href"]).query, keep_blank_values=False)
        prid = next((v[0] for k, v in qs.items() if k.lower() == "prid"), "")
        if prid.isdigit():
            seen.setdefault(int(prid), None)
    return list(seen)


@dataclass(frozen=True)
class PressRelease:
    prid: int
    title: str
    published: date | None
    pdf_url: str | None


def _parse_date(text: str) -> date | None:
    text = text.replace(".", "")
    for fmt in ("%b %d, %Y", "%B %d, %Y"):
        try:
            return datetime.strptime(re.sub(r"\s+", " ", text), fmt).date()
        except ValueError:
            continue
    return None


def parse_press_release(html: str, prid: int) -> PressRelease:
    soup = BeautifulSoup(html, "html.parser")
    published, title = None, ""
    headers = [td.get_text(" ", strip=True) for td in soup.select("td.tableheader")]
    for i, text in enumerate(headers):
        if (m := _DATE.search(text)):
            published = _parse_date(m.group(1))
            # The title is the header cell after the date cell.
            title = next((h for h in headers[i + 1:] if h), "")
            break
    pdf = next(
        (urldefrag(urljoin(PR_URL.format(prid), a["href"]))[0] for a in soup.find_all("a", href=True)
         if "/rdocs/pressrelease/pdfs/" in a["href"].lower() and a["href"].lower().endswith(".pdf")),
        None,
    )
    return PressRelease(prid, re.sub(r"\s+", " ", title), published, pdf)


def fiscal_year_of(d: date) -> int:
    return d.year if d.month >= 4 else d.year - 1


def classify(title: str, default: str) -> str:
    t = title.lower()
    if "minutes" in t and "monetary policy committee" in t:
        return "rbi_mpc_minutes"
    if "financial stability report" in t:
        return "rbi_fsr"
    if default == "rbi_policy" and re.search(r"monetary policy|policy statement|governor|resolution|statement on", t):
        return "rbi_policy_statement"
    return default if default != "rbi_policy" else "rbi_policy_other"


def _ref_from_press_release(pr: PressRelease, section_type: str, page_url: str) -> DocRef | None:
    if pr.published is None:
        log.warning("press release %d has no readable date; skipped (cannot be used in a backtest)", pr.prid)
        return None
    return DocRef(
        source=section_type, doc_type=classify(pr.title, section_type), title=pr.title or f"RBI press release {pr.prid}",
        url=PR_URL.format(pr.prid), landing_url=PR_URL.format(pr.prid),
        content_type="html", granularity="document",
        period_label=pr.published.strftime("%Y-%m"), fiscal_year=fiscal_year_of(pr.published),
        published_date=pr.published.isoformat(), date_basis="header",
    )


def _press_release_section(
    client: PoliteClient, page_url: str, section_type: str, from_year: int, to_year: int, known: set[str],
) -> Iterator[DocRef]:
    landing = client.get_text(page_url)
    seen: set[int] = set()
    # A tab's year is not always the calendar year of its documents, so over-fetch by one and
    # filter on each document's own date.
    for year in (y for y in available_years(landing) if from_year <= y <= to_year + 1):
        try:
            html = fetch_year(client, page_url, year, landing_html=landing)
        except HostGivenUp:
            raise
        except FetchError as exc:
            log.warning("%s year %d unavailable: %s", page_url, year, exc)
            continue
        for prid in press_release_ids(html):
            if prid in seen or PR_URL.format(prid) in known:
                continue
            seen.add(prid)
            try:
                pr = parse_press_release(client.get_text(PR_URL.format(prid)), prid)
            except HostGivenUp:
                raise
            except FetchError as exc:
                log.warning("press release %d unavailable: %s", prid, exc)
                continue
            ref = _ref_from_press_release(pr, section_type, page_url)
            if ref and from_year <= (ref.fiscal_year or 0) <= to_year:
                yield ref


def discover_rbi_policy(client, from_year=2010, to_year=9999, known=None) -> Iterator[DocRef]:
    yield from _press_release_section(client, POLICY_PAGE, "rbi_policy", from_year, to_year, known or set())


def discover_rbi_fsr(client, from_year=2010, to_year=9999, known=None) -> Iterator[DocRef]:
    yield from _press_release_section(client, FSR_PAGE, "rbi_fsr", from_year, to_year, known or set())


# ── Annual Report ────────────────────────────────────────────────────────

_AR_PDF = re.compile(r"/rdocs/annualreport/pdfs/([^/]+)\.pdf$", re.I)
# The combined report is "0<letters>" / "00<letters>" (0AR..., 0ANNUALREPORT..., 00A...); its chapters are
# numbered "01...", "02...", so a digit after the leading zero(s) means a chapter.
_AR_FULL = re.compile(r"^0{1,2}[A-Za-z]")


def parse_annual_report_page(html: str) -> tuple[list[str], int | None]:
    """(pdf urls in page order, prid of the release press release if linked)."""
    soup = BeautifulSoup(html, "html.parser")
    pdfs = list(dict.fromkeys(
        urldefrag(urljoin(AR_PAGE, a["href"].strip()))[0] for a in soup.find_all("a", href=True)
        if _AR_PDF.search(a["href"].strip())
    ))
    prids = press_release_ids(
        "".join(str(a) for a in soup.find_all("a", string=re.compile(r"press release", re.I)))
    )
    return pdfs, (prids[0] if prids else None)


def discover_rbi_annual_report(client, from_year=2010, to_year=9999, known=None) -> Iterator[DocRef]:
    landing = client.get_text(AR_PAGE)
    for year in (y for y in available_years(landing) if from_year <= y - 1 <= to_year):
        try:
            pdfs, prid = parse_annual_report_page(fetch_year(client, AR_PAGE, year, landing_html=landing))
        except HostGivenUp:
            raise
        except FetchError as exc:
            log.warning("annual report %d unavailable: %s", year, exc)
            continue
        if not pdfs:
            continue
        published = None
        if prid is not None:
            try:
                published = parse_press_release(client.get_text(PR_URL.format(prid)), prid).published
            except FetchError as exc:
                log.warning("annual report %d release date unavailable: %s", year, exc)
        has_full = any(_AR_FULL.match(_AR_PDF.search(u).group(1)) for u in pdfs)
        fy = year - 1  # the tab year is the release year; the report covers the FY ending that March
        # Older pages link no press release. The report is statutorily out by the end of September of
        # the release year (late August in practice; May in recent years), so that is a safe upper bound.
        published_iso = published.isoformat() if published else f"{year}-09-30"
        basis = "header" if published else "conservative_lag"
        for url in pdfs:
            stem = _AR_PDF.search(url).group(1)
            is_full = bool(_AR_FULL.match(stem))
            name = (re.match(r"\d*([A-Za-z]+)", stem) or re.match(r"(.*)", stem)).group(1).title()
            yield DocRef(
                source="rbi_annual_report", doc_type="rbi_annual_report",
                title=f"RBI Annual Report {fy}-{str(fy + 1)[-2:]}: {name}",
                url=url, period_label=f"{fy}-{str(fy + 1)[-2:]}", fiscal_year=fy,
                published_date=published_iso, date_basis=basis,
                granularity="volume" if is_full else "chapter",
                tier="core" if is_full or not has_full else "detail", landing_url=AR_PAGE,
                fetch_mode="manual",  # PDF host is behind bot-defense; see module docstring
            )
