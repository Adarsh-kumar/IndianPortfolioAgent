"""
indiabudget.gov.in: Economic Survey and Union Budget archives.

The site changed its URL scheme several times, so every year is reached from the two
archive index pages (which list all years) and its PDFs are collected from the year's
own pages. Nothing here hard-codes a per-year URL.
"""
from __future__ import annotations

import logging
import posixpath
import re
from collections import deque
from collections.abc import Iterator
from urllib.parse import unquote, urldefrag, urljoin, urlparse

from bs4 import BeautifulSoup

from indian_portfolio_agent.acquire.http import FetchError, HostGivenUp, PoliteClient
from indian_portfolio_agent.acquire.manifest import DocRef
from indian_portfolio_agent.acquire.sources import release_dates

log = logging.getLogger(__name__)

# Hard bound on pages fetched per year, so a year with a sprawling site cannot run away.
MAX_PAGES_PER_YEAR = 40

BASE = "https://www.indiabudget.gov.in/"
ES_INDEX = BASE + "economicsurvey/allpes.php"
UB_INDEX = BASE + "previous_union_budget.php"
SPEECH_INDEX = BASE + "bspeech.php"

_LABEL = re.compile(r"^(\d{4})\s*-\s*(\d{2,4})\s*(\(I\))?$")
_DEVANAGARI = re.compile(r"[ऀ-ॿ]")
_PAGE_EXT = {".php", ".asp", ".aspx", ".htm", ".html", ""}  # extensions that are web pages, not files


def parse_label(text: str) -> tuple[int, bool] | None:
    """'2024-2025(I)' -> (2024, True). Returns None if the text is not a year label."""
    m = _LABEL.match(text.strip())
    return (int(m.group(1)), bool(m.group(3))) if m else None


def period_label(start: int, interim: bool = False) -> str:
    return f"{start}-{str(start + 1)[-2:]}" + ("-interim" if interim else "")


def is_hindi(url: str, title: str = "") -> bool:
    base = unquote(urlparse(url).path.rsplit("/", 1)[-1])
    return bool(
        _DEVANAGARI.search(title) or re.search(r"hindi", url, re.I)
        or re.match(r"he(chap|preface|stat)", base, re.I)
    )


def list_year_pages(index_html: str, index_url: str) -> list[tuple[int, bool, str]]:
    """Parse an archive index into (start_year, interim, url), newest first."""
    out, seen = [], set()
    for a in BeautifulSoup(index_html, "html.parser").find_all("a", href=True):
        parsed = parse_label(a.get_text(" ", strip=True))
        if not parsed:
            continue
        url = urldefrag(urljoin(index_url, a["href"]))[0]
        if (parsed, url) not in seen and not url.lower().endswith(".pdf"):
            seen.add((parsed, url))
            out.append((parsed[0], parsed[1], url))
    return sorted(out, key=lambda t: (-t[0], t[1]))


def crawl_pdfs(
    client: PoliteClient, start_url: str, *, prefix: str, exclude: re.Pattern[str] | None = None,
    max_depth: int = 1, max_pages: int = MAX_PAGES_PER_YEAR, pdf_prefix: str | None = None,
) -> Iterator[tuple[str, str]]:
    """Yield (pdf_url, link_text) from a page and its same-site sub-pages (bounded depth).

    With ``pdf_prefix``, only PDFs under that prefix are yielded. Year pages link to archive
    pages that list *other* years' documents, and those must never be filed under this year.
    """
    queue, seen_pages, seen_pdfs = deque([(start_url, 0)]), {start_url}, set()
    fetched = 0
    while queue:
        if fetched >= max_pages:
            log.warning("page cap (%d) reached under %s; remaining pages skipped", max_pages, prefix)
            break
        page, depth = queue.popleft()
        fetched += 1
        log.info("fetch %s", page)
        try:
            html = client.get_text(page)
        except HostGivenUp:
            raise
        except FetchError:
            if page == start_url:
                raise
            continue  # a dead sub-page must not abort the whole year
        for a in BeautifulSoup(html, "html.parser").find_all("a", href=True):
            url = urldefrag(urljoin(page, a["href"].strip()))[0]
            if not url.startswith(("http://", "https://")) or (exclude and exclude.search(url)):
                continue
            path = urlparse(url).path.lower()
            if path.endswith(".pdf"):
                if pdf_prefix and not url.startswith(pdf_prefix):
                    continue
                if url not in seen_pdfs:
                    seen_pdfs.add(url)
                    yield url, a.get_text(" ", strip=True)
            elif (depth < max_depth and url.startswith(prefix) and url not in seen_pages
                  and posixpath.splitext(path)[1] in _PAGE_EXT):
                seen_pages.add(url)
                queue.append((url, depth + 1))


# ── Economic Survey ──────────────────────────────────────────────────────

_ES_TABLE = re.compile(r"/tab[\d.]+[A-Za-z]*\.pdf$", re.I)  # ~100 single statistical-table PDFs
_ES_VOLUME = re.compile(r"(^|/)(e?chapter[-_]?(vol\d?)?|.*combined.*)\.pdf$", re.I)


def discover_economic_survey(
    client: PoliteClient, from_year: int = 2009, to_year: int = 9999,
    known: set[str] | None = None,  # accepted for a uniform adapter signature; these sources are cheap to re-list
) -> Iterator[DocRef]:
    index = client.get_text(ES_INDEX)
    for start, interim, page in list_year_pages(index, ES_INDEX):
        if not from_year <= start <= to_year or interim:
            continue
        prefix = page.rsplit("/", 1)[0] + "/"
        date = release_dates.ECONOMIC_SURVEY.get(start)
        for url, text in crawl_pdfs(client, page, prefix=prefix, max_depth=0):
            if is_hindi(url, text) or _ES_TABLE.search(url):
                continue
            name = unquote(urlparse(url).path.rsplit("/", 1)[-1])
            yield DocRef(
                source="economic_survey", doc_type="economic_survey",
                title=text or name, url=url, period_label=period_label(start), fiscal_year=start,
                published_date=date, date_basis="curated" if date else "unknown",
                granularity="volume" if _ES_VOLUME.search(url) else "chapter",
            )


# ── Union Budget ─────────────────────────────────────────────────────────

# Not followed: the Economic Survey, and the speech/glance archives that list every past year.
_UB_EXCLUDE = re.compile(r"survey|economicsurvey|/es\d{4}|bspeech|budgetspeech|budgetglance|previous_union_budget", re.I)
_UB_TYPES = [
    (r"speech", "budget_speech"), (r"glance", "budget_at_a_glance"),
    (r"receipt", "receipts_budget"), (r"expenditure|ebudget|/eb", "expenditure_budget"),
    (r"finance.?bill|memorandum", "finance_bill"), (r"fiscal", "fiscal_policy_strategy"),
    (r"outcome", "outcome_budget"),
]


def classify_budget_doc(url: str, title: str) -> str:
    hay = f"{unquote(url)} {title}".lower()
    return next((t for pat, t in _UB_TYPES if re.search(pat, hay)), "union_budget_other")


# Tier is a whitelist of the high-signal documents, matched on the link *title* (stabler than
# filenames, which differ by era). Everything else, i.e. ~250 per-ministry demand files,
# customs notifications and numbered statements per year, is "detail" and opt-in.
_UB_CORE_TITLE = re.compile(
    r"^speech$|budget speech|highlights|at a glance|\(full\)|expenditure profile|finance bill"
    r"|memorandum explaining|fiscal policy|output outcome|outcome budget|key to budget"
    r"|implementation of budget announcements|ministry wise summary|summary of demands",
    re.I,
)


def classify_tier(url: str, title: str) -> str:
    return "core" if _UB_CORE_TITLE.search(title) else "detail"


def discover_budget_speeches(client: PoliteClient, from_year: int, to_year: int) -> Iterator[DocRef]:
    """Budget speeches come from one archive table (label -> PDF), not from the year pages.

    The year is read from each row's own label, so a speech can never be filed under the
    wrong year (and given the wrong release date) by where it happens to be linked from.
    """
    html = client.get_text(SPEECH_INDEX)
    seen: set[str] = set()
    for a in BeautifulSoup(html, "html.parser").find_all("a", href=True):
        parsed = parse_label(a.get_text(" ", strip=True))
        url = urldefrag(urljoin(SPEECH_INDEX, a["href"].strip()))[0]
        if not parsed or not url.lower().endswith(".pdf") or url in seen:
            continue
        start, interim = parsed
        if not from_year <= start <= to_year:
            continue
        seen.add(url)
        date = release_dates.UNION_BUDGET.get((start, interim))
        yield DocRef(
            source="union_budget", doc_type="budget_speech", title=f"Budget Speech {period_label(start, interim)}",
            url=url, period_label=period_label(start, interim), fiscal_year=start,
            published_date=date, date_basis="curated" if date else "unknown", tier="core",
        )


def discover_union_budget(
    client: PoliteClient, from_year: int = 2010, to_year: int = 9999,
    known: set[str] | None = None,  # accepted for a uniform adapter signature; these sources are cheap to re-list
) -> Iterator[DocRef]:
    yield from _discover_budget_year_pages(client, from_year, to_year)
    yield from discover_budget_speeches(client, from_year, to_year)


def _discover_budget_year_pages(client: PoliteClient, from_year: int, to_year: int) -> Iterator[DocRef]:
    index = client.get_text(UB_INDEX)
    for start, interim, page in list_year_pages(index, UB_INDEX):
        if not from_year <= start <= to_year:
            continue
        prefix = page.rsplit("/", 1)[0] + "/"
        date = release_dates.UNION_BUDGET.get((start, interim))
        for url, text in crawl_pdfs(client, page, prefix=prefix, exclude=_UB_EXCLUDE, max_depth=1, pdf_prefix=prefix):
            if is_hindi(url, text):
                continue
            name = unquote(urlparse(url).path.rsplit("/", 1)[-1])
            yield DocRef(
                source="union_budget", doc_type=classify_budget_doc(url, text),
                title=text or name, url=url, period_label=period_label(start, interim),
                fiscal_year=start, published_date=date, date_basis="curated" if date else "unknown",
                tier=classify_tier(url, text),
            )
